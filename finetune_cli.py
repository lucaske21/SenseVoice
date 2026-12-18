#!/usr/bin/env python
"""Validated single-node launcher for FunASR SenseVoice fine-tuning."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import yaml


LANGUAGES = {"<|zh|>", "<|en|>", "<|yue|>", "<|ja|>", "<|ko|>"}
EMOTIONS = {
    "<|HAPPY|>", "<|SAD|>", "<|ANGRY|>", "<|NEUTRAL|>", "<|FEARFUL|>",
    "<|DISGUSTED|>", "<|SURPRISED|>", "<|EMO_UNKNOWN|>",
}
EVENTS = {
    "<|BGM|>", "<|Speech|>", "<|Applause|>", "<|Laughter|>", "<|Cry|>",
    "<|Sneeze|>", "<|Breath|>", "<|Cough|>",
}
STYLES = {"<|withitn|>", "<|woitn|>"}


def mapping(value, name, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"{name}: missing {sorted(missing)}, unknown {sorted(extra)}")
    return value


def positive_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def nonempty(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    mapping(config, "config", ("model", "data", "output_dir", "gpu_count", "training"),
            ("model_revision",))
    nonempty(config["model"], "model")
    if "model_revision" in config:
        nonempty(config["model_revision"], "model_revision")
    nonempty(config["output_dir"], "output_dir")
    positive_int(config["gpu_count"], "gpu_count")
    data = mapping(config["data"], "data", ("train", "validation"))
    for key in ("train", "validation"):
        nonempty(data[key], f"data.{key}")
    train = mapping(
        config["training"], "training",
        ("batch_size", "learning_rate", "max_epochs", "resume"),
        ("num_workers", "log_interval", "validate_interval", "save_checkpoint_interval",
         "keep_nbest_models", "avg_nbest_model"),
    )
    for key in ("batch_size", "max_epochs"):
        positive_int(train[key], f"training.{key}")
    for key in ("num_workers", "log_interval", "validate_interval", "save_checkpoint_interval",
                "keep_nbest_models", "avg_nbest_model"):
        if key in train:
            positive_int(train[key], f"training.{key}", 0 if key == "num_workers" else 1)
    lr = train["learning_rate"]
    if isinstance(lr, bool) or not isinstance(lr, (float, int)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("training.learning_rate must be a positive finite number")
    if not isinstance(train["resume"], bool):
        raise ValueError("training.resume must be a boolean")
    return config


def audio_info(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate,channels:format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    info = json.loads(result.stdout)
    if not info.get("streams") or float(info["format"]["duration"]) <= 0:
        raise ValueError(f"no nonempty audio stream: {path}")


def validate_data(path):
    keys, sources = set(), set()
    required = ("key", "source", "source_len", "target", "target_len", "text_language",
                "emo_target", "event_target", "with_or_wo_itn")
    with open(path, encoding="utf-8") as stream:
        for line_num, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
                mapping(record, "sample", required)
                key = nonempty(record["key"], "key")
                source = Path(nonempty(record["source"], "source"))
                if key in keys:
                    raise ValueError(f"duplicate key: {key}")
                if not source.is_absolute() or not source.is_file():
                    raise ValueError(f"source must be an existing absolute file path: {source}")
                nonempty(record["target"], "target")
                for field in ("source_len", "target_len"):
                    positive_int(record[field], field)
                for field, allowed in (("text_language", LANGUAGES), ("emo_target", EMOTIONS),
                                       ("event_target", EVENTS), ("with_or_wo_itn", STYLES)):
                    if record[field] not in allowed:
                        raise ValueError(f"invalid {field}: {record[field]!r}")
                audio_info(source)
                keys.add(key)
                sources.add(source.resolve())
            except (ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
                raise ValueError(f"{path}:{line_num}: {exc}") from exc
    if not keys:
        raise ValueError(f"{path}: dataset is empty")
    return keys, sources


def validate(config):
    train_keys, train_sources = validate_data(config["data"]["train"])
    val_keys, val_sources = validate_data(config["data"]["validation"])
    if train_keys & val_keys or train_sources & val_sources:
        raise ValueError("training and validation datasets overlap by key or audio path")
    print(f"Validated {len(train_keys)} training and {len(val_keys)} validation samples")


def train_command(config):
    train = config["training"]
    overrides = {
        "model": config["model"],
        "trust_remote_code": True,
        "train_data_set_list": config["data"]["train"],
        "valid_data_set_list": config["data"]["validation"],
        "dataset_conf.data_split_num": 1,
        "dataset_conf.batch_sampler": "BatchSampler",
        "dataset_conf.batch_type": "token",
        "dataset_conf.batch_size": train["batch_size"],
        "dataset_conf.sort_size": 1024,
        "train_conf.max_epoch": train["max_epochs"],
        "train_conf.resume": train["resume"],
        "train_conf.use_deepspeed": False,
        "optim_conf.lr": train["learning_rate"],
        "output_dir": config["output_dir"],
    }
    if "model_revision" in config:
        overrides["model_revision"] = config["model_revision"]
    for key in ("num_workers",):
        if key in train:
            overrides[f"dataset_conf.{key}"] = train[key]
    for key in ("log_interval", "validate_interval", "save_checkpoint_interval",
                "keep_nbest_models", "avg_nbest_model"):
        if key in train:
            overrides[f"train_conf.{key}"] = train[key]
    return [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", f"--nproc_per_node={config['gpu_count']}",
        "--module", "funasr.bin.train_ds",
        *(f"++{key}={json.dumps(value, ensure_ascii=True)}" for key, value in overrides.items()),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "run"))
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        validate(config)
        if args.action == "run":
            import torch

            if torch.cuda.device_count() < config["gpu_count"]:
                raise ValueError(f"requested {config['gpu_count']} GPUs, found {torch.cuda.device_count()}")
            output = Path(config["output_dir"])
            output.mkdir(parents=True, exist_ok=True)
            if config["training"]["resume"] and not (output / "model.pt").is_file():
                raise ValueError(f"resume requested but {output / 'model.pt'} does not exist")
            if not config["training"]["resume"] and (output / "model.pt").exists():
                raise ValueError(f"{output / 'model.pt'} already exists; choose a new output directory or resume")
            os.execv(sys.executable, train_command(config))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
