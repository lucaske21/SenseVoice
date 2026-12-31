"""Optional, rank-aware MLflow hooks for the external FunASR trainer."""

from collections import deque
from functools import wraps
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import socket
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit


LOG = logging.getLogger(__name__)
_HOOKS = ("__init__", "log", "validate_epoch", "close")
_TRAIN_PARAMS = (
    "accum_grad", "avg_keep_nbest_models_type", "avg_nbest_model", "grad_clip",
    "keep_nbest_models", "log_interval", "max_epoch", "resume",
    "save_checkpoint_interval", "use_bf16", "use_deepspeed", "use_fp16",
    "validate_interval",
)
_SENSITIVE = re.compile(r"token|password|secret|key", re.IGNORECASE)
_SENSITIVE_ASSIGNMENT = re.compile(r"""(?:token|password|secret|key)[\w.-]*["']?\s*[:=]""",
                                   re.IGNORECASE)
_URL = re.compile(r"""[a-zA-Z][\w+.-]*://[^\s"'{}\[\],]+""")
_MAX_PENDING = 32


def _scalars(values):
    metrics = {}
    for name, value in values.items():
        if hasattr(value, "detach"):
            value = value.detach()
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value):
            metrics[name] = value
    return metrics


class _SDKLogs(logging.Filter):
    def __init__(self, tracking, host=None):
        super().__init__()
        self.tracking = tracking
        self.host = host

    def filter(self, record):
        if self.host is not None and self.host not in record.getMessage().lower():
            return True
        # SDK messages from background threads can include unsanitized URLs.
        if record.levelno >= logging.WARNING:
            self.tracking.warn(f"SDK reported a warning ({record.name})")
        return False


class Tracking:
    def __init__(self, uri, experiment, overrides, dist):
        self.uri = uri
        self.experiment = experiment
        self.overrides = overrides
        self.dist = dist
        self.rank = None
        self.run_id = None
        self.monitor = None
        self.mlflow = None
        self.pending = deque()
        self.warned = set()

    def warn(self, action, exc=None):
        if action not in self.warned:
            self.warned.add(action)
            detail = f" ({type(exc).__name__})" if exc is not None else ""
            LOG.warning("MLflow tracking: %s%s.", action, detail)

    def _try(self, action, function, *args):
        try:
            return function(*args)
        except Exception as exc:
            self.warn(action, exc)
            return None

    def install(self, trainer_type):
        missing = [name for name in _HOOKS if not callable(getattr(trainer_type, name, None))]
        if missing:
            self.warn(f"disabled; FunASR Trainer lacks working hooks: {', '.join(missing)}")
            return

        init, log, validate, close = (getattr(trainer_type, name) for name in _HOOKS)

        @wraps(init)
        def init_wrapper(trainer, *args, **kwargs):
            result = init(trainer, *args, **kwargs)
            if self.rank is None:
                self._try("could not initialize tracking", self._start, trainer)
            return result

        @wraps(log)
        def log_wrapper(trainer, *args, **kwargs):
            result = log(trainer, *args, **kwargs)
            tag = kwargs.get("tag", args[1] if len(args) > 1 else "train")
            if self.rank == 0 and self.run_id and tag == "train":
                loss_dict = kwargs.get("loss_dict", args[0] if args else None)
                self._try("could not log training metrics", self._log_train, trainer, loss_dict)
            return result

        @wraps(validate)
        def validate_wrapper(trainer, *args, **kwargs):
            result = validate(trainer, *args, **kwargs)
            if self.rank == 0 and self.run_id:
                self._try("could not log validation metrics", self._log_val, trainer)
            return result

        @wraps(close)
        def close_wrapper(trainer, *args, **kwargs):
            result = close(trainer, *args, **kwargs)
            self._stop_monitor()
            return result

        trainer_type.__init__ = init_wrapper
        trainer_type.log = log_wrapper
        trainer_type.validate_epoch = validate_wrapper
        trainer_type.close = close_wrapper

    def _load_mlflow(self):
        if self.mlflow is None:
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
            import mlflow

            sdk_logger = logging.getLogger("mlflow")
            if not sdk_logger.handlers:
                sdk_logger.addHandler(logging.StreamHandler())
            sdk_logger.propagate = False
            for handler in sdk_logger.handlers:
                handler.addFilter(_SDKLogs(self))
            host = urlsplit(self.uri).hostname
            if host:
                logging.getLogger("urllib3.connectionpool").addFilter(_SDKLogs(self, host))
            self.mlflow = mlflow
        return self.mlflow

    def _start(self, trainer):
        distributed = self.dist.is_initialized()
        self.rank = self.dist.get_rank() if distributed else trainer.rank
        active = None
        if self.rank == 0:
            active = self._try("could not start a run; proceeding without tracking",
                               self._start_run, trainer)
        run_id = [self.run_id]
        if distributed:
            device = None
            if self.dist.get_backend() == "nccl":
                from torch import device as torch_device

                device = torch_device("cuda", trainer.local_rank)
            self.dist.broadcast_object_list(run_id, src=0, device=device)
        self.run_id = run_id[0]
        if self.run_id and int(os.environ.get("LOCAL_RANK", trainer.local_rank)) == 0:
            self._try("could not start system metrics", self._start_monitor)
        if active is not None:
            self._try("could not log run parameters", self._log_params, trainer, active)

    def _start_run(self, trainer):
        mlflow = self._load_mlflow()
        mlflow.set_tracking_uri(self.uri)
        mlflow.set_experiment(self.experiment)
        output = Path(trainer.output_dir)
        path = output / "mlflow_run_id"
        uri_id = hashlib.sha256(self.uri.encode()).hexdigest()

        run_id = os.environ.get("MLFLOW_RUN_ID") or None
        if not run_id and trainer.resume and (output / "model.pt").exists() and path.exists():
            run_id = self._try("could not read saved run ID; creating a new run",
                               self._resume_id, path, uri_id)

        run_name = (os.environ.get("MLFLOW_RUN_NAME") or None) if not run_id else None
        active = mlflow.start_run(run_id=run_id, run_name=run_name, log_system_metrics=False)
        self.run_id = active.info.run_id
        self._try("could not save run ID for resume", self._save_id, path, uri_id)
        return active

    def _resume_id(self, path, uri_id):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["uri_id"] == uri_id and saved["experiment"] == self.experiment:
            run_id = saved["run_id"]
            if not isinstance(run_id, str) or not run_id:
                raise ValueError("Invalid saved run ID")
            return run_id
        return None

    def _save_id(self, path, uri_id):
        uri = urlsplit(self.uri)
        endpoint = f"{uri.scheme}://{uri.netloc.rsplit('@', 1)[-1]}" if uri.netloc else uri.scheme
        data = {"run_id": self.run_id, "experiment": self.experiment,
                "tracking_uri": endpoint, "uri_id": uri_id}
        tmp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
                tmp = Path(file.name)
                json.dump(data, file)
            tmp.replace(path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def _start_monitor(self):
        self._load_mlflow()
        from mlflow.system_metrics.system_metrics_monitor import SystemMetricsMonitor

        node_rank = os.environ.get("GROUP_RANK")
        if node_rank is None:
            node_rank = self.rank // int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        node_id = f"{socket.gethostname()}-{node_rank}"
        self.monitor = SystemMetricsMonitor(self.run_id, node_id=node_id, tracking_uri=self.uri,
                                            resume_logging=True)
        # MLflow otherwise lets a shared NODE_ID environment variable override this ID.
        self.monitor.node_id = node_id
        self.monitor.start()

    def _stop_monitor(self):
        if self.monitor is not None:
            monitor, self.monitor = self.monitor, None
            self._try("could not finish system metrics", monitor.finish)

    def _log_params(self, trainer, active):
        from mlflow.utils.validation import (
            MAX_ENTITY_KEY_LENGTH,
            MAX_PARAM_VAL_LENGTH,
            MAX_PARAMS_TAGS_PER_BATCH,
        )

        values = {f"train_conf.{name}": getattr(trainer, name) for name in _TRAIN_PARAMS
                  if hasattr(trainer, name)}
        for override in self.overrides:
            key, equals, value = override.partition("=")
            if equals and not key.startswith("-"):
                values[key.lstrip("+~")] = value
        auth_values = [value for name in ("TOKEN", "PASSWORD", "USERNAME")
                       if (value := os.environ.get(f"MLFLOW_TRACKING_{name}"))]
        params = {}
        for key, value in values.items():
            text = str(value)
            if (not key or len(key) > MAX_ENTITY_KEY_LENGTH or key in active.data.params
                    or _SENSITIVE.search(key) or _SENSITIVE_ASSIGNMENT.search(text)
                    or any(secret in text for secret in auth_values)):
                continue
            urls = (urlsplit(match.group()) for match in _URL.finditer(text))
            if any(url.username or url.password or url.query or url.fragment for url in urls):
                continue
            params[key] = text[:MAX_PARAM_VAL_LENGTH]
        items = list(params.items())
        for start in range(0, len(items), MAX_PARAMS_TAGS_PER_BATCH):
            batch = dict(items[start:start + MAX_PARAMS_TAGS_PER_BATCH])
            self._submit(self.mlflow.log_params, batch)

    def _log_train(self, trainer, loss_dict):
        if (loss_dict["batch_idx"] + 1) % trainer.log_interval != 0:
            return
        values = {f"train/{name}": value for name, value in loss_dict["stats"].items()}
        values.update({f"train/time/{name}": value
                       for name, value in loss_dict["speed_stats"].items()})
        values.update({"train/loss_rank0": loss_dict["loss"], "train/loss_avg": trainer.train_loss_avg,
                       "train/lr": loss_dict["lr"]})
        self._log_metrics(values, trainer.batch_total)

    def _log_val(self, trainer):
        self._log_metrics({"val/loss": trainer.val_loss_avg, "val/acc": trainer.val_acc_avg},
                          trainer.batch_total)

    def _log_metrics(self, values, step):
        metrics = _scalars(values)
        if metrics:
            self._submit(self.mlflow.log_metrics, metrics, step=step)

    def _reap(self):
        # The pinned SDK exposes wait(), but no public nonblocking completion check.
        while self.pending and all(future.done() for future in self.pending[0]._operation_futures):
            self._try("asynchronous upload failed", self.pending.popleft().wait)

    def _submit(self, log, values, **kwargs):
        self._reap()
        if len(self.pending) >= _MAX_PENDING:
            self.warn("upload queue is full; dropping new telemetry")
            return
        operation = log(values, synchronous=False, **kwargs)
        if operation is not None:
            self.pending.append(operation)

    def finish(self, status):
        self._stop_monitor()
        if self.rank == 0 and self.run_id:
            self._try("could not flush queued metrics", lambda: self.mlflow.flush_async_logging())
            self._try("could not collect upload results", self._reap)
            self._try("could not end the run", lambda: self.mlflow.end_run(status))
            self.run_id = None
