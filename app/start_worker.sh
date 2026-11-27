#!/usr/bin/env bash
set -euo pipefail

export HF_HOME="${HF_HOME:-/models/cache}"
export OCR_SOCKET_PATH="${OCR_SOCKET_PATH:-/tmp/ocr_worker.sock}"
mkdir -p "$HF_HOME" /app/output /models
rm -f "$OCR_SOCKET_PATH"

# The container's main process stays resident and loads the model exactly once.
# The evaluator invokes /app/app.py in short-lived processes via docker exec.
exec python3 -m app.worker
