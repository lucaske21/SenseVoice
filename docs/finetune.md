# Fine-tuning SenseVoiceSmall

This is a single-node GPU launcher for the FunASR 1.4.14 trainer. Prepare
separate manifests as described in [the data guide](finetune-data.md). The
training image is separate from the inference server.

## Build and run

Install Docker, an NVIDIA driver and NVIDIA Container Toolkit on the host. The
driver must support the image's CUDA runtime. Build or pull the training image:

```bash
docker build -f Dockerfile.finetune -t sensevoice-finetune .
```

Copy `finetune.yaml` and adjust it for the dataset, GPU count and output.
Paths in the YAML and manifests are container paths. For example, with audio
under `$PWD/my-data/audio` and manifests under `$PWD/my-data`:

```bash
docker run --rm \
  -v "$PWD/my-data:/data:ro" -v "$PWD/finetune.yaml:/config.yaml:ro" \
  sensevoice-finetune validate --config /config.yaml

mkdir -p outputs models
docker run --rm --gpus all --shm-size=2g \
  -v "$PWD/my-data:/data:ro" -v "$PWD/outputs:/outputs" \
  -v "$PWD/models:/models" -v "$PWD/finetune.yaml:/config.yaml:ro" \
  sensevoice-finetune run --config /config.yaml
```

`gpu_count` controls the local `torchrun` process count; it must not exceed
visible GPUs. `batch_size` is a FunASR token batch budget, not the number of
samples. Adjust it for audio lengths and GPU memory. Logs go to stdout/stderr;
FunASR writes checkpoints and its effective configuration under `output_dir`.
To resume, set `training.resume: true` and mount the same output directory
containing `model.pt`. The launcher refuses both a missing resume checkpoint and
an accidental fresh run over an existing checkpoint.

The image exposes the CLI as `sensevoice-train`; its Docker entrypoint is the
same command. Configuration keys are strict; see `finetune.yaml` for all
supported settings. `model` can be a model ID or an absolute local model
directory. Set `model_revision` to a verified immutable ModelScope revision
for remote models; the sample intentionally does not claim an unverified
revision. FunASR uses `trust_remote_code=true` and can execute model-provided
code and install its requirements: use only trusted, reviewed model artifacts.
The trainer uses the model's downloaded code/configuration rather than
necessarily using this repository's `model.py`.

The base image is digest-pinned and FunASR/PyYAML versions are pinned; other
Python dependencies are resolved at build time, not locked. The image records
`/app/installed-requirements.txt`. For strict reproducibility also retain the
image digest, model revision, data version and effective training config.

## CI

The training workflow builds on PRs and runs unit tests plus a public-audio
data smoke test. On `main`, it publishes
`ghcr.io/lucaske21/sensevoice-finetune:<first-seven-commit-characters>` and
records the full commit and image digest. Package visibility and GHCR write
permissions are controlled by repository/organization settings.

The separate manually dispatched GPU workflow requires a trusted self-hosted
Linux x64 runner labeled `sensevoice-gpu`, with Docker, NVIDIA Container
Toolkit, GPU capacity, network access and enough disk for the image, model and
checkpoints. Run it on `main` with a verified immutable model revision. It uses
public LibriSpeech audio, checks that training creates a checkpoint, and
attempts a resume. Never expose a privileged self-hosted runner to untrusted PR
code. Standard GitHub-hosted CI validates data and packaging, not GPU training.
