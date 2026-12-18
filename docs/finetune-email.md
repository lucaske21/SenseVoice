# Email draft

**Subject:** SenseVoice fine-tuning data format

Hi team,

SenseVoice fine-tuning uses separate UTF-8 JSONL files for training and
validation, with one audio segment and its transcript per line. Each record
also includes an ID, audio and transcript length estimates, language, emotion,
sound-event and text-normalization labels.

Please ensure audio paths are accessible in the training container, labels match
the recordings, and training and validation samples do not overlap. The
[data format guide](finetune-data.md) contains the complete schema and
preparation guidance.

Best,

[Your name]
