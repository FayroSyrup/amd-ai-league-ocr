from PIL import Image

from app.ocr_engine import clean_model_transcription, image_to_data_url


def test_clean_model_transcription_removes_answer_prefix() -> None:
    assert clean_model_transcription("Transcription: 7ABC123") == "7ABC123"


def test_clean_model_transcription_joins_multiline_text() -> None:
    assert clean_model_transcription("ROAD WORK\nAHEAD") == "ROAD WORK AHEAD"


def test_clean_model_transcription_removes_code_fence() -> None:
    assert clean_model_transcription("```text\nSTOP\n```") == "STOP"


def test_clean_model_transcription_preserves_chinese_registration() -> None:
    assert clean_model_transcription('"京 A·12345"') == "京 A·12345"


def test_clean_model_transcription_keeps_visible_punctuation() -> None:
    assert clean_model_transcription("JHT 2951") == "JHT 2951"


def test_image_to_data_url_returns_png_data_url() -> None:
    value = image_to_data_url(Image.new("RGB", (3, 3), "white"))
    assert value.startswith("data:image/png;base64,")
