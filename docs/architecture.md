# Architecture

## Runtime contract

The grading harness invokes `python3 /app/app.py --input-image <path>` inside an already-running container. The CLI writes `/app/output/<input_stem>_output.json` with a required string field named `text`. It omits `confidence` unless a calibrated score is available.

## Process model

The Docker container's main process runs `python3 -m app.worker`. The worker initializes Qwen3-VL once, runs a warm-up inference before creating its readiness socket, validates requests and keeps the model resident. Every evaluator CLI process sends the image to the worker over a container-local Unix-domain socket and writes the JSON output.

This avoids loading an 8B model once per image. It assumes the grading harness keeps one container alive for the ten `docker exec` calls and does not override the configured command. That assumption is explicitly listed as needing confirmation with LabLab. A Unix socket is private to the container; the application opens no network port.

## Docker package layout

- `/app/app.py`: evaluator entrypoint.
- `/app/app/`: importable Python package (`app.contract`, `app.worker`, etc.).
- `/app/requirements.txt`: Python dependencies.
- `/models/cache`: Hugging Face model cache.
- `/app/output`: generated JSON files.

The package is copied to `/app/app/`, not directly over `/app/`, so imports work when `/app/app.py` is executed as a script.

## Model candidate

Initial candidate: `Qwen/Qwen3-VL-8B-Instruct`. It is an OCR-capable vision-language model and is used here as a candidate, not as a claim of hidden-test accuracy. The processor caps image pixels at 1024 x 1024 as an initial memory/latency setting. The Qwen3-VL chat message uses the documented `url` field with an in-memory PNG data URL. This setting must be benchmarked on AMD hardware; small plate characters may require a different resolution strategy.

The model is downloaded into the Docker image at build time to avoid relying on a multi-gigabyte runtime download within the 10-minute startup budget. The resulting image must remain under 60 GiB uncompressed.

## Inference behavior

- Image validation: Pillow verifies PNG, JPEG or TIFF and converts the first frame to EXIF-corrected RGB.
- Prompt: asks for literal transcription only and encodes the special US/Chinese plate and sign rules.
- Generation: deterministic decoding (`do_sample=False`) with a short output token cap.
- Cleanup: strips common wrappers/prefixes only. It does not apply scoring normalization to the output.
- Confidence: omitted because no calibration method has been implemented.

## Risks to measure

- Qwen3-VL-8B startup, warm-up and generation performance on the actual AMD GPU.
- OCR accuracy on difficult/hidden images.
- Processor pixel cap versus small license-plate character legibility.
- Model image-download size and final uncompressed Docker image size.
- The grading harness's container lifecycle and resident-worker compatibility.
- 30-second per-image and 10-minute ten-image limits.


## Qwen3-VL Transformers API

The adapter uses `AutoProcessor` and `AutoModelForMultimodalLM`, matching the current Qwen3-VL Hugging Face model-card example. The input `BatchFeature` is passed intact to `generate()`; do not drop processor fields unless a real ROCm run demonstrates a model-specific incompatibility. The image processor pixel limits are set on `processor.image_processor` after loading.
