"""Client for the container-local resident OCR worker."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path


def request_transcription(socket_path: str, input_image: str) -> str:
    """Request one transcription from the model process over a Unix socket."""
    request = json.dumps(
        {"input_image": str(Path(input_image).resolve())},
        ensure_ascii=False,
    ).encode("utf-8") + b"\n"

    timeout = float(os.getenv("OCR_WORKER_TIMEOUT_SECONDS", "29"))
    if timeout <= 0:
        raise ValueError("OCR_WORKER_TIMEOUT_SECONDS must be positive")

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        try:
            client.connect(socket_path)
        except OSError as exc:
            raise RuntimeError(
                f"OCR worker socket unavailable at {socket_path}. "
                "The container must start and load the resident GPU worker first."
            ) from exc

        client.sendall(request)
        response_bytes = bytearray()
        while b"\n" not in response_bytes:
            chunk = client.recv(65536)
            if not chunk:
                break
            response_bytes.extend(chunk)
            if len(response_bytes) > 1024 * 1024:
                raise RuntimeError("OCR worker response exceeded 1 MiB")

    if not response_bytes:
        raise RuntimeError("OCR worker returned an empty response")

    first_line = bytes(response_bytes).split(b"\n", 1)[0]
    try:
        response = json.loads(first_line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("OCR worker returned invalid JSON") from exc

    if not response.get("ok"):
        raise RuntimeError(str(response.get("error", "Unknown OCR worker error")))

    text = response.get("text")
    if not isinstance(text, str):
        raise RuntimeError("OCR worker response did not contain a string 'text' field")
    return text
