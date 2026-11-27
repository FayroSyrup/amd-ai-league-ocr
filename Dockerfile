FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HOME=/models/cache \
    OCR_SOCKET_PATH=/tmp/ocr_worker.sock \
    OCR_MODEL_ID=Qwen/Qwen3-VL-8B-Instruct \
    OCR_MAX_NEW_TOKENS=64 \
    OCR_WORKER_TIMEOUT_SECONDS=29

WORKDIR /app
RUN mkdir -p /app/app /app/output /models/cache

COPY requirements.txt /app/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /app/requirements.txt

# Cache the public model in the image so container startup is not dependent on
# downloading multi-gigabyte weights within the 10-minute startup allowance.
# This increases image size; verify the uncompressed image remains <= 60 GiB.
RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-VL-8B-Instruct', ignore_patterns=['*.msgpack', '*.h5', '*.ot'])"

# The model download above must run online during image build. Enable offline
# loading only after the model has been cached in /models/cache.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Keep the importable package at /app/app while exposing the required evaluator
# script at /app/app.py. Do not flatten or squash the mandated base image.
COPY app/ /app/app/
COPY app/app.py /app/app.py
RUN chmod +x /app/app/start_worker.sh

# The resident worker loads the model once. The evaluator invokes
# `python3 /app/app.py --input-image ...` in the already-running container.
CMD ["/bin/bash", "/app/app/start_worker.sh"]

# Readiness becomes healthy only after the resident model has loaded and warmed up.
HEALTHCHECK --interval=5s --timeout=2s --start-period=10m --retries=3 CMD test -S /tmp/ocr_worker.sock || exit 1
COPY tools/benchmark_samples.py /opt/ocr-tools/benchmark_samples.py
