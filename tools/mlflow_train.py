"""Run an external FunASR trainer under torchrun with optional MLflow tracking."""

import importlib.util
import logging
import os
from pathlib import Path
import runpy
import signal
import sys


class TrainingSignal(BaseException):
    pass


def _interrupt(signum, frame):
    raise TrainingSignal(signum, frame)


def _load_tracker():
    path = Path(__file__).resolve().parents[1] / "utils" / "mlflow_tracking.py"
    spec = importlib.util.spec_from_file_location("_sensevoice_mlflow_tracking", path)
    tracker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tracker)
    return tracker


def main():
    train_tool = sys.argv.pop(1)
    sys.argv[0] = train_tool
    sys.path[0] = str(Path(train_tool).resolve().parent)

    tracking = None
    uri = os.environ.get("COMPUTE_MLFLOW_TRACKING_URI")
    experiment = os.environ.get("COMPUTE_MLFLOW_EXPERIMENT_NAME")
    if uri and experiment:
        try:
            import torch.distributed as dist
            from funasr.train_utils.trainer_ds import Trainer
        except ImportError as exc:
            logging.warning("MLflow tracking disabled: cannot import the FunASR Trainer (%s).",
                            type(exc).__name__)
        else:
            tracking = _load_tracker().Tracking(uri, experiment, sys.argv[1:], dist)
            tracking.install(Trainer)

    if tracking is None:
        runpy.run_path(train_tool, run_name="__main__")
        return

    previous = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        handler = signal.getsignal(sig)
        if handler != signal.SIG_IGN:
            previous[sig] = signal.signal(sig, _interrupt)

    status = "FAILED"
    interrupted = None
    try:
        try:
            runpy.run_path(train_tool, run_name="__main__")
            status = "FINISHED"
        except (TrainingSignal, KeyboardInterrupt):
            status = "KILLED"
            raise
        except SystemExit as exc:
            if exc.code is None or exc.code == 0:
                status = "FINISHED"
            raise
        finally:
            tracking.finish(status)
    except TrainingSignal as exc:
        interrupted = exc.args
        if status != "KILLED":
            tracking.finish("KILLED")
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    if interrupted is not None:
        signum, frame = interrupted
        handler = previous[signum]
        if callable(handler):
            handler(signum, frame)
        else:
            signal.raise_signal(signum)


if __name__ == "__main__":
    main()
