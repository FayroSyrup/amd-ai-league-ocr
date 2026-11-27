from PIL import Image

from app.ocr_engine import build_ocr_messages, clean_model_transcription, image_to_data_url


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


def test_qwen3vl_message_uses_documented_image_url_field() -> None:
    image = Image.new("RGB", (3, 3), "white")
    messages = build_ocr_messages(image)
    image_item = messages[0]["content"][0]
    assert image_item["type"] == "image"
    assert image_item["url"].startswith("data:image/png;base64,")
    assert "image" not in image_item


def test_qwen3vl_engine_uses_documented_auto_model_and_pixel_limits(monkeypatch) -> None:
    import sys
    import types

    from app.ocr_engine import Qwen3VLEngine

    calls = {}
    image_processor = types.SimpleNamespace(min_pixels=None, max_pixels=None)
    fake_processor = types.SimpleNamespace(image_processor=image_processor)

    class FakeModel:
        device = "cuda:0"

        def eval(self):
            calls["eval"] = True

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def get_device_name(_index):
            return "AMD Instinct test GPU"

        @staticmethod
        def is_bf16_supported():
            return True

    fake_torch = types.SimpleNamespace(
        cuda=FakeCuda(),
        version=types.SimpleNamespace(hip="10.0-test"),
        bfloat16="bfloat16",
        float16="float16",
    )

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(model_id):
            calls["processor_model_id"] = model_id
            return fake_processor

    class FakeAutoModelForMultimodalLM:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["model_model_id"] = model_id
            calls["model_kwargs"] = kwargs
            return FakeModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = FakeAutoProcessor
    fake_transformers.AutoModelForMultimodalLM = FakeAutoModelForMultimodalLM

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setenv("OCR_MIN_PIXELS", "50176")
    monkeypatch.setenv("OCR_MAX_PIXELS", "262144")

    engine = Qwen3VLEngine()

    assert calls["processor_model_id"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert calls["model_model_id"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert image_processor.min_pixels == 50176
    assert image_processor.max_pixels == 262144
    assert calls["model_kwargs"]["device_map"] == "auto"
    assert calls["eval"] is True
    assert engine.device_name == "AMD Instinct test GPU"
