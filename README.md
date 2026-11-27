# AMD AI League — Match 2 OCR

An AMD ROCm-powered OCR submission candidate for the AMD AI League Match 2 challenge. It accepts one PNG, JPEG or TIFF image and writes the transcription JSON expected by the evaluator.

> **Validation status:** Windows contract tests validate the CLI, JSON schema, image loading and helper logic only. They do not validate OCR accuracy, ROCm execution, GPU VRAM use, Docker startup time or hidden-set performance. Those checks require a compatible AMD GPU and the exact competition environment.

## Challenge contract

The evaluator invokes the script inside the already-running container:

```bash
python3 /app/app.py --input-image /app/input/image_01.png
```

The required output is:

```text
/app/output/image_01_output.json
```

Example:

```json
{
  "text": "7ABC123"
}
```

`text` is required and must be a string. `confidence` is optional and is intentionally omitted because this implementation does not yet produce a calibrated confidence estimate.

The task covers US and Chinese license plates, stop signs, speed signs and multiline work-zone signs, including blur, glare, noise, low light and off-axis views. For US plates, exclude the jurisdiction banner/slogan. For Chinese plates, preserve province characters that are part of the registration. For multiline signs, read top-to-bottom and join lines with one space.

The evaluator normalizes both predicted and expected text by uppercasing, removing whitespace, and removing `-`, `.`, `·` and `_`. `app/normalization.py` mirrors this for tests only; the submitted output is not rewritten with that helper.

## Repository layout

```text
amd-ai-league-ocr/
├── app/
│   ├── app.py                 # evaluator CLI
│   ├── contract.py            # arguments and JSON output
│   ├── image_utils.py         # PNG/JPEG/TIFF validation
│   ├── normalization.py       # evaluator normalization helper
│   ├── ocr_engine.py          # Qwen3-VL inference adapter
│   ├── worker.py              # resident GPU process
│   ├── worker_client.py       # local Unix-socket client
│   └── start_worker.sh
├── tests/
├── tools/
│   └── benchmark_samples.py   # ten public sample regression runner
├── docs/
├── Dockerfile
├── requirements.txt
└── README.md
```

## Local Windows development

Local development uses Python 3.12 and does not install the VLM or ROCm runtime. On this project's 8 GB Windows PC, use the local environment for code, tests and Git only.

```powershell
Set-Location D:\RWZ\amd-ai-league-ocr
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests use fake engines. Passing them is not evidence of OCR accuracy or AMD GPU compliance.

## AMD ROCm container

The challenge brief mandates this exact base image:

```dockerfile
FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0
```

The Dockerfile installs the Qwen3-VL Transformers dependencies and downloads the public model into the Hugging Face cache at build time. The inference adapter follows the current Hugging Face Qwen3-VL example using `AutoProcessor` and `AutoModelForMultimodalLM`; image pixel limits are configured on the processor image component. This moves the multi-gigabyte download out of the container startup window, at the cost of a larger Docker image. Verify the uncompressed size remains at most 60 GiB.

The package is copied to `/app/app/` and the evaluator entrypoint to `/app/app.py`. This layout is intentional: `python3 /app/app.py` can import `app.contract` from the package directory.

Build only on a Linux environment with Docker access to the mandated ROCm base image:

```bash
docker build -t amd-ai-league-ocr:latest .
```

The container's main process starts `app.worker`, which loads the model once, runs a one-token warm-up, and only then creates its readiness socket. The Docker health check follows that socket so a running container is not reported healthy before inference is ready. Each evaluator invocation of `/app/app.py` sends one image request to that resident process. This is not an HTTP endpoint and does not expose a network port.

**Harness compatibility must be confirmed.** This design assumes the evaluator keeps the submitted container alive between per-image `docker exec` invocations, as implied by the brief's wording. If LabLab's harness starts a fresh container per image, overrides the container command, or does not permit a resident local worker, this architecture must be adapted with organizer guidance.

## Mandatory pre-submission checks

- Exact ROCm base image identity preserved; do not squash or flatten layers.
- Publicly pullable image reference; do not commit the image reference to this public source repository.
- No API keys, tokens, `.env` files, or cloud credentials in source or image.
- `/app/app.py` accepts `--input-image <path>`.
- `/app/requirements.txt` exists.
- Model files are under `/models` (the Hugging Face cache is `/models/cache`).
- PNG, JPEG and TIFF inputs work.
- JSON output uses `<input_stem>_output.json` under `/app/output/`.
- Actual AMD GPU use is confirmed; CPU fallback is rejected.
- Peak VRAM is in the required 1–48 GiB range (respect the brief's 1% upper tolerance).
- Startup <= 10 minutes, per-image inference <= 30 seconds, all ten images <= 10 minutes.
- Uncompressed image size <= 60 GiB.
- Hidden-set accuracy has not been measured by local unit tests.

The ten public examples can be checked after copying the separate sample bundle to `/app/samples` with `python3 /opt/ocr-tools/benchmark_samples.py`. This is a public-sample regression check, not hidden-set evaluation.

See [docs/evaluation.md](docs/evaluation.md) and [docs/architecture.md](docs/architecture.md).
