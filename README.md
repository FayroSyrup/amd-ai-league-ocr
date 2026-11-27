# AMD AI League — Match 2 OCR

An AMD ROCm-based OCR submission for the AMD AI League Match 2 challenge. The application reads one image per invocation and writes the required JSON result under `/app/output/`.

> **Important:** Local Windows development and unit tests do not satisfy the competition's ROCm/GPU evaluation gate. Final evaluation must use the exact ROCm base image and an AMD GPU with 1–48 GiB VRAM, and must pass the competition's time limits.

## Challenge contract

The evaluator invokes:

```bash
python3 /app/app.py --input-image /app/input/image_01.png
```

For that input, the application writes:

```text
/app/output/image_01_output.json
```

Required JSON field: `text` (string). `confidence` is optional and is omitted unless the engine can provide a calibrated confidence value.

Accepted formats: PNG, JPEG, TIFF. The OCR instruction must handle US and Chinese plates, stop signs, speed signs, work-zone signs, blur, glare, noise, low light and off-axis views. Return only visible text, in reading order. Drop surrounding jurisdiction banners and slogans from US plates, but preserve Chinese province characters that belong to the registration.

The evaluator normalizes output by uppercasing, removing whitespace, and removing `-`, `.`, `·`, and `_`. The implementation preserves the transcription rather than blindly deleting meaningful visible characters.

## Architecture

- `app.py`: evaluator entry point at `/app/app.py`; writes one JSON result per input image.
- `contract.py`: command-line argument parsing and JSON output contract.
- `worker.py`: loads the VLM once and serves local Unix-domain-socket requests. No network endpoint is exposed.
- `ocr_engine.py`: Qwen3-VL inference adapter.
- `image_utils.py`: image validation, EXIF orientation and RGB conversion.
- `normalization.py`: challenge-specific comparison normalization for tests only.

The resident worker is intended to keep model weights in GPU memory while the evaluator invokes `app.py` for multiple images. Validate that the competition harness allows a background worker in the already-running container before finalizing this design. The brief says there is no external service or endpoint; this project uses only a container-local Unix socket, not an HTTP service.

## Local Windows development

This project can be developed on Windows without AMD GPU access. Your Ryzen 5 5600G system is suitable for source code, tests, Git, documentation and image-contract work, but your integrated Radeon GPU is not supported by the ROCm version used for this challenge. Do not try to run the 8B VLM locally on the 8 GB system RAM.

PowerShell (use D: for project files):

```powershell
Set-Location D:\
New-Item -ItemType Directory -Force D:\Projects | Out-Null
Set-Location D:\Projects
Expand-Archive -Path "$env:USERPROFILE\Downloads\amd-ai-league-ocr-starter.zip" -DestinationPath . -Force
Set-Location .\amd-ai-league-ocr-starter
```

Create an isolated environment for contract tests (Python 3.12 is recommended for the local test tools):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
pytest -q
```

The local tests use a deterministic fake engine only to verify CLI-independent behavior and the JSON contract. They do not claim OCR accuracy and must never be used for the submitted GPU evaluation.

## AMD ROCm container

The challenge brief mandates this exact base image:

```dockerfile
FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0
```

The base image provides PyTorch and Pillow. `requirements.txt` intentionally does not reinstall PyTorch.

The Docker image starts a resident worker, which loads `Qwen/Qwen3-VL-8B-Instruct` and then waits on a local Unix socket. The evaluator's `app.py` calls the worker for each image. This is a proposed way to satisfy the brief's “load your model once” instruction; it must be validated against the actual harness before submission.

Build (on a compatible Linux/AMD GPU environment):

```bash
docker build -t amd-ai-league-ocr:latest .
```

Before publishing, validate:

1. The final image retains the exact mandated base layers.
2. Uncompressed image size is at most 60 GiB.
3. Container/model startup is within 10 minutes.
4. Each image completes within 30 seconds.
5. All ten images complete within 10 minutes.
6. Peak GPU VRAM remains between 1 and 48 GiB (with the brief's stated upper tolerance).
7. The image accepts PNG, JPEG and TIFF.
8. The output path and JSON schema are exact.

Do not publish or submit a container until GPU use and time limits have been measured on AMD hardware.

## Model choice

Initial candidate: `Qwen/Qwen3-VL-8B-Instruct`. Its model card describes OCR support including low-light, blur and tilted images, and provides a Transformers loading example. This is a candidate, not a guarantee of high hidden-test accuracy. Benchmark alternatives if the AMD GPU runtime or latency is not adequate.

## Environment variables

- `OCR_MODEL_ID`: model ID (default `Qwen/Qwen3-VL-8B-Instruct`).
- `OCR_SOCKET_PATH`: worker Unix socket path (default `/tmp/ocr_worker.sock`).
- `OCR_MAX_NEW_TOKENS`: generation limit (default `128`).
- `HF_HOME`: model cache path (Docker defaults to `/models/cache`).

Never put credentials, API keys, tokens, model access tokens, `.env` files or cloud credentials into the repository or Docker image.
