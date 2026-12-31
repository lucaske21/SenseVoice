from concurrent.futures import Future
from contextlib import ExitStack
import json
import logging
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from tools import mlflow_train
from utils.mlflow_tracking import Tracking


class FakeTrainer:
    def __init__(self, output_dir, rank=0, local_rank=0, resume=True):
        self.output_dir = output_dir
        self.rank = rank
        self.local_rank = local_rank
        self.resume = resume
        self.log_interval = 2
        self.train_loss_avg = 0.8
        self.batch_total = 0

    def log(self, loss_dict, tag="train", **kwargs):
        return tag, kwargs

    def validate_epoch(self, **kwargs):
        self.val_loss_avg = 0.5
        self.val_acc_avg = float("nan")
        return kwargs

    def close(self, **kwargs):
        return kwargs


class TrackingTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        self.uri = "http://trainer:uri-credential@tracking.invalid:5000"
        self.experiment = "training"
        self.run_id = "run-123"
        self.mlflow = Mock()
        self.mlflow.start_run.return_value = SimpleNamespace(
            info=SimpleNamespace(run_id=self.run_id), data=SimpleNamespace(params={}))
        self.mlflow.log_metrics.return_value = None
        self.mlflow.log_params.return_value = None
        self.monitor = Mock()
        self.make_monitor = Mock(return_value=self.monitor)
        self.dist = Mock()
        self.dist.is_initialized.return_value = False
        self.dist.get_backend.return_value = "gloo"
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {}, clear=True))
        stack.enter_context(patch.dict(sys.modules, {
            "mlflow": self.mlflow,
            "mlflow.system_metrics.system_metrics_monitor": SimpleNamespace(
                SystemMetricsMonitor=self.make_monitor),
            "mlflow.utils.validation": SimpleNamespace(
                MAX_ENTITY_KEY_LENGTH=250, MAX_PARAM_VAL_LENGTH=6000, MAX_PARAMS_TAGS_PER_BATCH=100),
        }))
        for name in ("mlflow", "urllib3.connectionpool"):
            logger = logging.getLogger(name)
            for attr in ("handlers", "filters"):
                stack.enter_context(patch.object(logger, attr, getattr(logger, attr).copy()))
            stack.enter_context(patch.object(logger, "propagate", logger.propagate))

    def make_tracker(self, **kwargs):
        trainer_class = type("Trainer", (FakeTrainer,), {})
        tracking = Tracking(kwargs.get("uri", self.uri), kwargs.get("experiment", self.experiment),
                            kwargs.get("overrides", []), self.dist)
        tracking.install(trainer_class)
        self.addCleanup(tracking.finish, "FINISHED")
        return tracking, trainer_class

    def test_model_metrics_follow_trainer_interval_and_restored_step(self):
        tracking, trainer_class = self.make_tracker()
        trainer = trainer_class(self.output)
        trainer.batch_total = 815
        loss = {"loss": 1.25, "lr": 0.0002, "batch_idx": 0,
                "stats": {"acc_rich": 0.75, "unused": None, "invalid": float("inf")},
                "speed_stats": {"forward": "0.013", "invalid": "nan"}}
        self.assertEqual(trainer.log(loss), ("train", {}))
        loss["batch_idx"] = 1
        self.assertEqual(trainer.log(loss, "val"), ("val", {}))
        self.mlflow.log_metrics.assert_not_called()
        self.assertEqual(trainer.log(loss_dict=loss, tag="train", extra=1), ("train", {"extra": 1}))
        self.assertEqual(trainer.validate_epoch(epoch=3), {"epoch": 3})
        self.assertEqual(self.mlflow.log_metrics.call_args_list, [
            call({"train/loss_rank0": 1.25, "train/loss_avg": 0.8, "train/lr": 0.0002,
                  "train/acc_rich": 0.75, "train/time/forward": 0.013}, synchronous=False, step=815),
            call({"val/loss": 0.5}, synchronous=False, step=815),
        ])
        self.assertEqual(trainer.close(writer="original"), {"writer": "original"})
        self.monitor.finish.assert_called_once()
        tracking.finish("FINISHED")
        self.monitor.finish.assert_called_once()
        self.assertLess(self.mlflow.mock_calls.index(call.flush_async_logging()),
                        self.mlflow.mock_calls.index(call.end_run("FINISHED")))

    def test_only_node_leaders_monitor_and_only_global_zero_owns_the_run(self):
        self.dist.is_initialized.return_value = True
        for rank, local_rank, node in ((0, 0, "0"), (1, 1, "0"), (4, 0, "1")):
            with self.subTest(rank=rank), patch.dict(
                os.environ, LOCAL_RANK=str(local_rank), GROUP_RANK=node,
                MLFLOW_SYSTEM_METRICS_NODE_ID="shared",
            ), patch("socket.gethostname", return_value="host"):
                self.mlflow.reset_mock()
                self.make_monitor.reset_mock()
                self.dist.broadcast_object_list.reset_mock()
                self.dist.get_rank.return_value = rank

                def broadcast(value, **kwargs):
                    self.assertEqual(value, [self.run_id if rank == 0 else None])
                    value[0] = self.run_id

                self.dist.broadcast_object_list.side_effect = broadcast
                tracking, trainer_class = self.make_tracker()
                trainer_class(self.output, rank=rank, local_rank=local_rank)
                self.dist.broadcast_object_list.assert_called_once()
                if local_rank == 0:
                    self.make_monitor.assert_called_once_with(
                        self.run_id, node_id=f"host-{node}", tracking_uri=self.uri,
                        resume_logging=True)
                    self.assertEqual(self.monitor.node_id, f"host-{node}")
                else:
                    self.make_monitor.assert_not_called()
                tracking.finish("FINISHED")
                if rank == 0:
                    self.mlflow.start_run.assert_called_once_with(run_id=None, run_name=None,
                                                                  log_system_metrics=False)
                    self.mlflow.log_params.assert_called_once()
                    self.mlflow.end_run.assert_called_once_with("FINISHED")
                else:
                    self.mlflow.start_run.assert_not_called()
                    self.mlflow.log_params.assert_not_called()
                    self.mlflow.end_run.assert_not_called()

    def test_run_id_reuse_requires_checkpoint_resume_and_matching_server(self):
        tracking, trainer_class = self.make_tracker()
        trainer_class(self.output)
        tracking.finish("FINISHED")
        path = self.output / "mlflow_run_id"
        original = path.read_text()
        self.assertEqual(json.loads(original)["tracking_uri"], "http://tracking.invalid:5000")
        self.assertNotIn("uri-credential", original)
        for checkpoint, resume, uri, experiment, manual, expected in (
            (False, True, self.uri, self.experiment, "", None),
            (True, False, self.uri, self.experiment, "", None),
            (True, True, self.uri, self.experiment, "", self.run_id),
            (True, True, self.uri + "/other", self.experiment, "", None),
            (True, True, self.uri, "other", "", None),
            (True, True, self.uri, self.experiment, "explicit", "explicit"),
        ):
            with self.subTest(checkpoint=checkpoint, resume=resume, experiment=experiment,
                              manual=bool(manual)), patch.dict(
                                  os.environ, MLFLOW_RUN_ID=manual, MLFLOW_RUN_NAME="new-name"):
                checkpoint_path = self.output / "model.pt"
                if checkpoint:
                    checkpoint_path.mkdir(exist_ok=True)
                path.write_text(original)
                tracker, trainer_class = self.make_tracker(uri=uri, experiment=experiment)
                trainer_class(self.output, resume=resume)
                self.mlflow.start_run.assert_called_with(
                    run_id=expected, run_name=None if expected else "new-name",
                    log_system_metrics=False)
                tracker.finish("FINISHED")

    def test_empty_run_name_uses_default(self):
        with patch.dict(os.environ, MLFLOW_RUN_NAME=""):
            tracking, trainer_class = self.make_tracker()
            trainer_class(self.output)
            self.mlflow.start_run.assert_called_once_with(
                run_id=None, run_name=None, log_system_metrics=False)
            tracking.finish("FINISHED")

    def test_params_exclude_credentials_and_preserve_existing_params(self):
        self.mlflow.start_run.return_value.data.params["model"] = "previous"
        os.environ["MLFLOW_TRACKING_TOKEN"] = "auth-value"
        _, trainer_class = self.make_tracker(overrides=[
            "++optim_conf.lr=0.1", "++model=replacement",
            "++dataset_conf.extra={password:sample}", "++db_key=sample",
            f"++endpoint={self.uri}", "++auth=auth-value", "++long=" + "a" * 6500,
            "++" + "k" * 251 + "=invalid",
        ])
        trainer_class(self.output)
        self.mlflow.log_params.assert_called_once_with({
            "optim_conf.lr": "0.1", "train_conf.log_interval": "2", "train_conf.resume": "True",
            "long": "a" * 6000,
        }, synchronous=False)

    def test_setup_errors_broadcast_none_and_do_not_leak_the_uri(self):
        self.dist.is_initialized.return_value = True
        self.dist.get_rank.return_value = 0
        self.mlflow.set_experiment.side_effect = RuntimeError(self.uri)
        tracking, trainer_class = self.make_tracker()
        with self.assertLogs(level="WARNING") as logs:
            trainer_class(self.output)
        self.assertIn("proceeding without tracking", " ".join(logs.output))
        self.assertNotIn("uri-credential", " ".join(logs.output))
        self.dist.broadcast_object_list.assert_called_once_with([None], src=0, device=None)
        self.make_monitor.assert_not_called()
        tracking.finish("FAILED")
        self.mlflow.end_run.assert_not_called()

    def test_upload_and_cleanup_errors_do_not_raise(self):
        tracking, trainer_class = self.make_tracker()
        trainer = trainer_class(self.output)
        self.mlflow.log_metrics.side_effect = RuntimeError(self.uri)
        self.mlflow.flush_async_logging.side_effect = RuntimeError(self.uri)
        self.monitor.finish.side_effect = RuntimeError(self.uri)
        with self.assertLogs(level="WARNING") as logs:
            trainer.validate_epoch()
            trainer.validate_epoch()
            tracking.finish("FAILED")
        output = " ".join(logs.output)
        self.assertEqual(output.count("could not log validation metrics"), 1)
        self.assertNotIn("uri-credential", output)
        self.mlflow.end_run.assert_called_once_with("FAILED")

    def test_slow_async_uploads_do_not_accumulate_unbounded_work(self):
        tracking, trainer_class = self.make_tracker()
        trainer = trainer_class(self.output)
        pending = Mock(_operation_futures=[Future()])
        self.mlflow.log_metrics.return_value = pending
        with self.assertLogs(level="WARNING") as logs:
            for _ in range(50):
                trainer.validate_epoch()
        self.assertGreater(self.mlflow.log_metrics.call_count, 0)
        self.assertLess(self.mlflow.log_metrics.call_count, 50)
        self.assertEqual(" ".join(logs.output).count("queue is full"), 1)
        pending.wait.assert_not_called()
        pending._operation_futures[0].set_result(None)
        trainer.validate_epoch()
        self.assertTrue(pending.wait.called)
        tracking.finish("FINISHED")

    def test_missing_hooks_leave_trainer_unmodified(self):
        class IncompatibleTrainer:
            def close(self):
                return "original"

        with self.assertLogs(level="WARNING") as logs:
            Tracking(self.uri, self.experiment, [], self.dist).install(IncompatibleTrainer)
        self.assertIn("validate_epoch", " ".join(logs.output))
        self.assertEqual(IncompatibleTrainer().close(), "original")


class WrapperTest(unittest.TestCase):
    def setUp(self):
        dist = ModuleType("torch.distributed")
        torch = ModuleType("torch")
        torch.distributed = dist
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, {
            "torch": torch, "torch.distributed": dist,
            "funasr.train_utils.trainer_ds": SimpleNamespace(Trainer=FakeTrainer),
        }))
        self.tracking = Mock()
        helper = SimpleNamespace(Tracking=lambda *_: self.tracking)
        stack.enter_context(patch.object(mlflow_train, "_load_tracker", return_value=helper))
        stack.enter_context(patch.object(sys, "path", sys.path.copy()))
        self.run_trainer = stack.enter_context(patch.object(mlflow_train.runpy, "run_path"))

    def test_statuses_preserve_external_trainer_exit(self):
        for error, status in ((None, "FINISHED"), (SystemExit(0), "FINISHED"),
                              (SystemExit(3), "FAILED"), (ValueError("trainer failed"), "FAILED"),
                              (KeyboardInterrupt(), "KILLED")):
            with self.subTest(status=status), patch.dict(os.environ, {
                "COMPUTE_MLFLOW_TRACKING_URI": "http://tracking.invalid",
                "COMPUTE_MLFLOW_EXPERIMENT_NAME": "test",
            }), patch.object(sys, "argv", ["wrapper.py", "/actual bin/funasr-train-ds", "++x=1"]):
                self.tracking.reset_mock()
                self.run_trainer.reset_mock()
                self.run_trainer.side_effect = error
                if error is None:
                    mlflow_train.main()
                else:
                    with self.assertRaises(type(error)) as outgoing:
                        mlflow_train.main()
                    self.assertIs(outgoing.exception, error)
                self.assertEqual(sys.argv, ["/actual bin/funasr-train-ds", "++x=1"])
                self.assertEqual(sys.path[0], "/actual bin")
                self.run_trainer.assert_called_once_with("/actual bin/funasr-train-ds",
                                                          run_name="__main__")
                self.tracking.finish.assert_called_once_with(status)

    def test_sigterm_marks_killed_before_chaining_original_handler(self):
        chain = Mock()
        previous = signal.signal(signal.SIGTERM, chain)
        self.addCleanup(signal.signal, signal.SIGTERM, previous)
        self.run_trainer.side_effect = lambda *args, **kwargs: signal.raise_signal(signal.SIGTERM)
        chain.side_effect = lambda *_: self.tracking.finish.assert_called_once_with("KILLED")
        with patch.dict(os.environ, COMPUTE_MLFLOW_TRACKING_URI="http://tracking.invalid",
                        COMPUTE_MLFLOW_EXPERIMENT_NAME="test"), patch.object(
            sys, "argv", ["wrapper.py", "train_ds.py"],
        ):
            mlflow_train.main()
        chain.assert_called_once()
        self.assertEqual(chain.call_args.args[0], signal.SIGTERM)
