"""Resident model worker: loads the VLM once and handles evaluator requests."""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any

from app.image_utils import load_rgb_image
from app.ocr_engine import Qwen3VLEngine

SOCKET_PATH = os.getenv("OCR_SOCKET_PATH", "/tmp/ocr_worker.sock")


def handle_request(request: dict[str, Any], engine: Any) -> dict[str, Any]:
    """Validate a worker request, run OCR and return a JSON-safe response."""
    input_path = request.get("input_image")
    if not isinstance(input_path, str) or not input_path.strip():
        raise ValueError("Request must include input_image as a non-empty string")

    image = load_rgb_image(input_path)
    transcription = engine.recognize(image)
    if not isinstance(transcription, str):
        raise TypeError("OCR engine returned a non-string transcription")
    return {"ok": True, "text": transcription}


def _send(connection: socket.socket, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n"
    connection.sendall(encoded)


def main() -> int:
    socket_file = Path(SOCKET_PATH)
    socket_file.parent.mkdir(parents=True, exist_ok=True)
    socket_file.unlink(missing_ok=True)

    startup_started = __import__("time").perf_counter()
    print("[worker] Loading OCR model once; startup must remain within 10 minutes...", flush=True)
    engine = Qwen3VLEngine()
    engine.warmup()
    startup_seconds = __import__("time").perf_counter() - startup_started
    print(
        f"[worker] Model loaded and warmed up in {startup_seconds:.2f}s. "
        "Listening on the container-local Unix socket.",
        flush=True,
    )

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_file))
    os.chmod(socket_file, 0o660)
    server.listen(4)

    def shutdown(_signum: int, _frame: object) -> None:
        try:
            server.close()
        finally:
            socket_file.unlink(missing_ok=True)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    while True:
        try:
            connection, _ = server.accept()
        except OSError:
            break

        with connection:
            try:
                stream = connection.makefile("rb")
                line = stream.readline(1024 * 1024)
                if not line:
                    continue
                request = json.loads(line.decode("utf-8"))
                if not isinstance(request, dict):
                    raise ValueError("Request payload must be a JSON object")
                _send(connection, handle_request(request, engine))
            except Exception as exc:
                print(f"[worker] Request failed: {exc}", file=sys.stderr, flush=True)
                try:
                    _send(connection, {"ok": False, "error": str(exc)})
                except OSError:
                    pass

    socket_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
