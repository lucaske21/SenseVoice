"""Convert a few samples from the verified LibriSpeech test-clean archive."""

import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile
import wave


def prepare(archive, output):
    output = Path(output)
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    candidates = {}
    transcripts = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = Path(member.name)
            if name.suffix == ".flac" and len(candidates) < 12:
                with tar.extractfile(member) as stream:
                    candidates[name.stem] = stream.read()
            elif name.name.endswith(".trans.txt"):
                with tar.extractfile(member) as stream:
                    for line in io.TextIOWrapper(stream, encoding="utf-8"):
                        key, text = line.strip().split(maxsplit=1)
                        transcripts[key] = text
            if len(candidates.keys() & transcripts.keys()) >= 12:
                break

    records = []
    for key in candidates:
        if key not in transcripts:
            continue
        audio = audio_dir / f"{key}.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", "pipe:0", "-ac", "1",
             "-ar", "16000", str(audio)],
            input=candidates[key], check=True,
        )
        with wave.open(str(audio), "rb") as wav:
            frames = max(1, round(wav.getnframes() / wav.getframerate() * 100))
        if frames > 1500:
            audio.unlink()
            continue
        text = transcripts[key].lower()
        records.append({
            "key": key, "source": str(audio.resolve()), "source_len": frames,
            "target": text, "target_len": len(text.split()), "text_language": "<|en|>",
            "emo_target": "<|EMO_UNKNOWN|>", "event_target": "<|Speech|>",
            "with_or_wo_itn": "<|woitn|>",
        })
        if len(records) == 4:
            break
    if len(records) < 2:
        raise ValueError("archive did not contain two suitable audio/transcript pairs")
    for name, items in (("train.jsonl", records[:-1]), ("val.jsonl", records[-1:])):
        with (output / name).open("w", encoding="utf-8") as stream:
            for record in items:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Prepared {len(records) - 1} train and 1 validation samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("output")
    args = parser.parse_args()
    prepare(args.archive, args.output)
