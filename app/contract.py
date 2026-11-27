"""Command-line interface and exact JSON output contract for the evaluator."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Protocol

from PIL import Image

from app.image_utils import load_rgb_image
from app.worker_client import request_transcription


class Transcriber(Protocol):
    def recognize(self, image: Image.Image) -> str:
        """Return the text transcribed from an RGB image."""


def output_path_for(input_path: str | Path, output_dir: str | Path = "/app/output") -> Path:
    """Return the required `<input_stem>_output.json` path."""
    source = Path(input_path)
    return Path(output_dir) / f"{source.stem}_output.json"


def write_result(
    output_path: str | Path,
    text: str,
    confidence: float | None = None,
) -> None:
    """Write a valid result atomically; confidence is omitted unless supplied."""
    if not isinstance(text, str):
        raise TypeError("OCR transcription must be a string")

    payload: dict[str, Any] = {"text": text}
    if confidence is not None:
        value = float(confidence)
        if not 0.0 <= value <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        payload["confidence"] = value

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AMD AI League Match 2 OCR: transcribe one image to JSON."
    )
    parser.add_argument(
        "--input-image",
        required=True,
        help="Path to one PNG, JPEG or TIFF image supplied by the evaluator.",
    )
    return parser


def run_with_engine(
    input_image: str | Path,
    engine: Transcriber,
    output_dir: str | Path,
) -> Path:
    """Run a transcriber directly; used for local contract tests and diagnostics."""
    image = load_rgb_image(input_image)
    text = engine.recognize(image)
    destination = output_path_for(input_image, output_dir)
    write_result(destination, text)
    return destination


def main(
    argv: list[str] | None = None,
    *,
    transcription_request: Callable[[str, str], str] | None = None,
    output_dir: str | Path | None = None,
) -> int:
    """CLI used by the grading harness; delegates inference to the resident worker."""
    args = build_parser().parse_args(argv)
    socket_path = os.getenv("OCR_SOCKET_PATH", "/tmp/ocr_worker.sock")
    request = transcription_request or request_transcription

    try:
        # The worker keeps the VLM resident in GPU memory. The CLI process is
        # short-lived and handles only one evaluator invocation.
        text = request(socket_path, args.input_image)
        destination = output_path_for(
            args.input_image,
            output_dir if output_dir is not None else os.getenv("OCR_OUTPUT_DIR", "/app/output"),
        )
        write_result(destination, text)
        print(f"Wrote OCR result: {destination}")
        return 0
    except Exception as exc:  # Keep stderr informative for evaluator diagnostics.
        print(f"OCR failed: {exc}", file=sys.stderr)
        return 1
