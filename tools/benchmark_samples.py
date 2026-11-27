#!/usr/bin/env python3
"""Run the ten public Match 2 sample images through the resident OCR worker."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

APP = Path("/app/app.py")


def normalize(text: str) -> str:
    return "".join(ch for ch in text.upper() if not ch.isspace() and ch not in "-.·_")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", type=Path, default=Path("/app/samples"))
    parser.add_argument(
        "--expected-file", type=Path, default=Path("/app/samples/expected.json")
    )
    parser.add_argument(
        "--results-file", type=Path, default=Path("/app/samples/benchmark-results.json")
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    if not APP.is_file():
        parser.error(f"Evaluator entrypoint not found: {APP}")
    expected: dict[str, str] = json.loads(args.expected_file.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    passed = 0
    for filename, expected_text in expected.items():
        source = args.samples_dir / filename
        start = time.perf_counter()
        row: dict[str, Any] = {
            "image": filename,
            "expected": expected_text,
            "predicted": None,
            "latency_seconds": None,
            "passed": False,
            "error": None,
        }
        try:
            completed = subprocess.run(
                [sys.executable, str(APP), "--input-image", str(source)],
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
            elapsed = time.perf_counter() - start
            row["latency_seconds"] = round(elapsed, 3)
            output = Path("/app/output") / f"{source.stem}_output.json"
            if completed.returncode != 0:
                row["error"] = (completed.stderr or completed.stdout).strip()
            elif not output.is_file():
                row["error"] = f"Missing output JSON: {output}"
            else:
                result = json.loads(output.read_text(encoding="utf-8"))
                predicted = result.get("text")
                row["predicted"] = predicted
                if isinstance(predicted, str):
                    row["passed"] = normalize(predicted) == normalize(expected_text)
        except subprocess.TimeoutExpired:
            row["latency_seconds"] = round(time.perf_counter() - start, 3)
            row["error"] = f"Exceeded {args.timeout:.1f}s per-image timeout"
        except Exception as exc:  # Keep the benchmark running across all cases.
            row["latency_seconds"] = round(time.perf_counter() - start, 3)
            row["error"] = f"{type(exc).__name__}: {exc}"

        passed += int(row["passed"])
        rows.append(row)
        status = "PASS" if row["passed"] else "FAIL"
        print(
            f"[{status}] {filename}: expected={expected_text!r} "
            f"predicted={row['predicted']!r} latency={row['latency_seconds']}s"
        )
        if row["error"]:
            print(f"       error: {row['error']}")

    total = len(rows)
    summary = {
        "passed": passed,
        "total": total,
        "accuracy": passed / total if total else 0.0,
        "results": rows,
    }
    args.results_file.parent.mkdir(parents=True, exist_ok=True)
    args.results_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nPublic sample result: {passed}/{total} ({summary['accuracy']:.1%})")
    print(f"Detailed results: {args.results_file}")
    print("Reminder: these ten public samples are not the hidden evaluation set.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
