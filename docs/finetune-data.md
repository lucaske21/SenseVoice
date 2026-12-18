# SenseVoice fine-tuning data

The training and validation manifests are UTF-8 JSON Lines: one JSON object per
audio segment, with no array wrapper. Both use the same schema:

```json
{"key":"utt-001","source":"/data/audio/utt-001.wav","source_len":350,"target":"这是测试语音","target_len":6,"text_language":"<|zh|>","emo_target":"<|EMO_UNKNOWN|>","event_target":"<|Speech|>","with_or_wo_itn":"<|woitn|>"}
```

| Field | Meaning |
| --- | --- |
| `key` | Unique sample ID; use distinct IDs across splits. |
| `source` | Absolute audio-file path **inside the container**. |
| `source_len` | Positive approximate fbank-frame count. The upstream converter estimates 100 frames per second for local files. |
| `target` | Nonempty transcript of the segment. |
| `target_len` | Positive approximate transcript length. The upstream converter counts whitespace-separated words when spaces exist, otherwise characters; it is not the model token count. |
| `text_language` | `<|zh|>`, `<|en|>`, `<|yue|>`, `<|ja|>` or `<|ko|>`. |
| `emo_target` | Emotion label, for example `<|NEUTRAL|>` or `<|EMO_UNKNOWN|>`. |
| `event_target` | Sound event, for example `<|Speech|>`. |
| `with_or_wo_itn` | `<|withitn|>` for punctuated/normalized text or `<|woitn|>` for the other style. |

The validator requires all these fields, rejects additional fields, checks
labels, paths, audio headers/duration and split overlap by key or resolved path.
It cannot establish transcript correctness, identify duplicate recordings
under different names, or verify label quality. Split by speaker or recording
session where appropriate to reduce leakage. Use short, correctly aligned
segments; 16 kHz mono WAV is a convenient interchange format.

Length estimates affect filtering and dynamic batching. Do not copy the
example lengths to other recordings. The FunASR 1.4.14 index defaults to a
maximum source length of 2048 and combined source/target length of 2200,
unless overridden by model configuration; its SenseVoice CTC dataset also
skips transcripts exceeding 200 model tokens. Check the effective model
configuration and training logs for filtering. The repository's
`data/*_example.jsonl` files refer to inaccessible paths and are schema
examples, not usable training data.

## Preparation

The upstream `sensevoice2jsonl` utility accepts Kaldi-style `wav.scp` and
transcript files, optionally with language, emotion and event labels. See the
[repository guide](../README_zh.md#微调) for commands and supported labels.
When labels are missing, the utility can infer them using a model; these are
pseudo-labels and should be reviewed. Its local-file length calculation should
not be assumed correct for URL inputs. Make generated paths absolute and
accessible at the same paths in the container.

The CI smoke test uses a few samples from [LibriSpeech test-clean](https://www.openslr.org/12),
downloaded as an archive and checked against the SHA-256 published in
[torchaudio's dataset implementation](https://github.com/pytorch/audio/blob/main/src/torchaudio/datasets/librispeech.py).
These samples test the pipeline only, not model quality. English and speech
labels follow the dataset; emotion is marked unknown rather than asserted.
Review the dataset license before any other use or redistribution.
