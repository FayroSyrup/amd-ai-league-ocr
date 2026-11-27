import json
from pathlib import Path

import pytest
from PIL import Image

from app.contract import main, output_path_for, run_with_engine, write_result


class FakeEngine:
    """Deterministic test double; it is not an OCR implementation."""

    def recognize(self, image: Image.Image) -> str:
        assert image.mode == "RGB"
        return "TEST TRANSCRIPTION"


def test_output_name_matches_challenge_contract(tmp_path: Path) -> None:
    assert output_path_for("/app/input/image_01.png", tmp_path) == (
        tmp_path / "image_01_output.json"
    )


def test_write_result_omits_uncalibrated_confidence(tmp_path: Path) -> None:
    destination = tmp_path / "out.json"
    write_result(destination, "京 A·12345")
    assert json.loads(destination.read_text(encoding="utf-8")) == {"text": "京 A·12345"}


def test_write_result_accepts_optional_valid_confidence(tmp_path: Path) -> None:
    destination = tmp_path / "out.json"
    write_result(destination, "STOP", 0.92)
    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "text": "STOP",
        "confidence": 0.92,
    }


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_write_result_rejects_out_of_range_confidence(
    tmp_path: Path, confidence: float
) -> None:
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        write_result(tmp_path / "out.json", "STOP", confidence)


def test_write_result_rejects_non_string_text(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="must be a string"):
        write_result(tmp_path / "out.json", None)  # type: ignore[arg-type]


def test_run_with_engine_writes_expected_json(tmp_path: Path) -> None:
    source = tmp_path / "test.png"
    Image.new("RGBA", (32, 32), color=(255, 255, 255, 128)).save(source)
    destination = run_with_engine(source, FakeEngine(), tmp_path / "output")
    assert destination.name == "test_output.json"
    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "text": "TEST TRANSCRIPTION"
    }


def test_main_uses_worker_and_writes_required_output(tmp_path: Path) -> None:
    source = tmp_path / "plate.png"
    Image.new("RGB", (8, 8), color="white").save(source)
    calls: list[tuple[str, str]] = []

    def fake_request(socket_path: str, input_image: str) -> str:
        calls.append((socket_path, input_image))
        return "7ABC123"

    output_dir = tmp_path / "result"
    result = main(
        ["--input-image", str(source)],
        transcription_request=fake_request,
        output_dir=output_dir,
    )

    assert result == 0
    assert calls == [("/tmp/ocr_worker.sock", str(source))]
    assert json.loads((output_dir / "plate_output.json").read_text()) == {
        "text": "7ABC123"
    }


def test_main_returns_nonzero_when_worker_fails(tmp_path: Path) -> None:
    source = tmp_path / "plate.png"
    Image.new("RGB", (8, 8), color="white").save(source)

    def failing_request(_socket_path: str, _input_image: str) -> str:
        raise RuntimeError("worker unavailable")

    assert main(
        ["--input-image", str(source)],
        transcription_request=failing_request,
        output_dir=tmp_path / "result",
    ) == 1
