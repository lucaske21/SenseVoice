import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import wave

from hydra.core.override_parser.overrides_parser import OverridesParser

import finetune_cli
from scripts.prepare_librispeech_smoke import prepare


class FineTuneTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.audio = self.root / "sample.wav"
        self.audio.touch()
        self.record = {
            "key": "a", "source": str(self.audio), "source_len": 100,
            "target": "hello", "target_len": 1, "text_language": "<|en|>",
            "emo_target": "<|EMO_UNKNOWN|>", "event_target": "<|Speech|>",
            "with_or_wo_itn": "<|woitn|>",
        }

    def write_jsonl(self, name, records):
        path = self.root / name
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        return str(path)

    @patch("finetune_cli.audio_info")
    def test_validate_rejects_bad_data_and_overlapping_splits(self, audio_info):
        train = self.write_jsonl("train.jsonl", [self.record])
        duplicate = self.write_jsonl("duplicate.jsonl", [self.record, self.record])
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            finetune_cli.validate_data(duplicate)
        bad = dict(self.record, text_language="<|fr|>")
        with self.assertRaisesRegex(ValueError, "invalid text_language"):
            finetune_cli.validate_data(self.write_jsonl("bad.jsonl", [bad]))
        val = self.write_jsonl("val.jsonl", [dict(self.record, key="b")])
        with self.assertRaisesRegex(ValueError, "overlap"):
            finetune_cli.validate({"data": {"train": train, "validation": val}})
        self.assertTrue(audio_info.called)

    def test_configuration_rejects_invalid_values_and_unknown_keys(self):
        config = {
            "model": "model", "data": {"train": "train", "validation": "val"},
            "output_dir": "/out", "gpu_count": 1,
            "training": {"batch_size": 100, "learning_rate": 0.001,
                         "max_epochs": 2, "resume": False},
        }
        path = self.root / "config.yaml"
        path.write_text(json.dumps(config))
        self.assertEqual(finetune_cli.load_config(path), config)
        config["gpu_count"] = True
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "gpu_count"):
            finetune_cli.load_config(path)
        config["gpu_count"] = 1
        config["training"]["resum"] = True
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "unknown"):
            finetune_cli.load_config(path)

    def test_training_command_maps_paths_and_options_without_a_shell(self):
        config = {
            "model": "local model", "model_revision": "revision",
            "data": {"train": "/data/train file.jsonl", "validation": "/data/val.jsonl"},
            "output_dir": "/out", "gpu_count": 2,
            "training": {"batch_size": 100, "learning_rate": 0.001,
                         "max_epochs": 2, "resume": True, "num_workers": 0},
        }
        command = finetune_cli.train_command(config)
        self.assertIn("--nproc_per_node=2", command)
        self.assertIn('++train_data_set_list="/data/train file.jsonl"', command)
        self.assertIn('++model_revision="revision"', command)
        self.assertIn("++train_conf.resume=true", command)
        self.assertIn("++dataset_conf.num_workers=0", command)
        overrides = OverridesParser.create().parse_overrides(
            [argument for argument in command if argument.startswith("++")]
        )
        values = {override.key_or_group: override.value() for override in overrides}
        self.assertEqual(values["train_data_set_list"], "/data/train file.jsonl")
        self.assertIs(values["train_conf.resume"], True)
        self.assertEqual(values["optim_conf.lr"], 0.001)

    def test_prepare_handles_transcript_before_audio(self):
        archive = self.root / "data.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name, data in (
                ("1/1.trans.txt", b"one FIRST SAMPLE\ntwo SECOND SAMPLE\n"),
                ("1/one.flac", b"audio1"),
                ("1/two.flac", b"audio2"),
            ):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))

        def fake_ffmpeg(args, **kwargs):
            with wave.open(args[-1], "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(b"\0\0" * 16000)

        with patch("scripts.prepare_librispeech_smoke.subprocess.run", side_effect=fake_ffmpeg):
            prepare(archive, self.root / "data")
        train = json.loads((self.root / "data/train.jsonl").read_text())
        val = json.loads((self.root / "data/val.jsonl").read_text())
        self.assertEqual(train["target"], "first sample")
        self.assertEqual(train["source_len"], 100)
        self.assertNotEqual(train["source"], val["source"])
        self.assertEqual(train["emo_target"], "<|EMO_UNKNOWN|>")


if __name__ == "__main__":
    unittest.main()
