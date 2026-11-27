from pathlib import Path

import pytest
from PIL import Image

from app.worker import handle_request


class FakeEngine:
    def recognize(self, image: Image.Image) -> str:
        assert image.mode == "RGB"
        return "STOP"


def test_handle_request_validates_and_transcribes(tmp_path: Path) -> None:
    source = tmp_path / "sign.png"
    Image.new("RGB", (12, 12), "white").save(source)
    assert handle_request({"input_image": str(source)}, FakeEngine()) == {
        "ok": True,
        "text": "STOP",
    }


@pytest.mark.parametrize("payload", [{}, {"input_image": None}, {"input_image": "  "}])
def test_handle_request_rejects_missing_path(payload: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="input_image"):
        handle_request(payload, FakeEngine())


def test_handle_request_rejects_non_string_transcription(tmp_path: Path) -> None:
    source = tmp_path / "sign.png"
    Image.new("RGB", (12, 12), "white").save(source)

    class BadEngine:
        def recognize(self, _image: Image.Image) -> None:
            return None

    with pytest.raises(TypeError, match="non-string"):
        handle_request({"input_image": str(source)}, BadEngine())
