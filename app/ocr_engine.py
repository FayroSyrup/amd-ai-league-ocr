"""Qwen3-VL OCR adapter for AMD ROCm/PyTorch inference.

The model is initialized once by worker.py. Imports for PyTorch and
Transformers are lazy so local Windows contract tests do not need a GPU runtime
or multi-gigabyte model dependencies.
"""

from __future__ import annotations

import base64
import os
import time
from io import BytesIO
from typing import Protocol

from PIL import Image

OCR_INSTRUCTION = """Read and transcribe the visible text in this image for an OCR benchmark.
Return ONLY the transcription. Do not explain, summarize, label, translate, or
add markdown, quotation marks, confidence commentary, or text not present.

Examples of the required transcription convention:
- A US plate showing CALIFORNIA above 7ABC123 -> 7ABC123
- A Beijing plate showing 京 A·12345 -> 京 A·12345
- A three-line sign showing ROAD / WORK / AHEAD -> ROAD WORK AHEAD
- A sign showing SPEED / LIMIT / 65 -> SPEED LIMIT 65

Transcription rules:
- US vehicle license plate: return only the registration characters. Exclude
  state names, jurisdiction banners, slogans, and other text printed around it.
- Chinese vehicle license plate: preserve the complete registration, including
  the leading province character and letter; do not drop those characters.
- Road sign: transcribe all text that belongs to the sign, including words and
  numbers. Do not add units that are not printed.
- Multiline signs: read from top to bottom and join lines with one space.
- Preserve letters, digits and non-Latin characters exactly as visible.
- Inspect carefully for blur, motion blur, glare, noise, low light and skew.
- If no text is legible, return an empty string.
"""


class OCREngine(Protocol):
    def recognize(self, image: Image.Image) -> str:
        """Return a plain-text transcription for an RGB image."""


def image_to_data_url(image: Image.Image) -> str:
    """Encode a PIL image as a local PNG data URL for the Qwen chat template."""
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_ocr_messages(image: Image.Image) -> list[dict[str, object]]:
    """Build a Qwen3-VL-compatible message with a local data URL."""
    if not isinstance(image, Image.Image):
        raise TypeError("build_ocr_messages() expects a PIL.Image.Image")
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "url": image_to_data_url(image)},
                {"type": "text", "text": OCR_INSTRUCTION},
            ],
        }
    ]


def clean_model_transcription(raw: str) -> str:
    """Remove common answer wrappers without applying scoring normalization."""
    if not isinstance(raw, str):
        raise TypeError("model output must be a string")

    text = raw.strip()
    if not text:
        return ""

    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
        if "\n" in text:
            first_line, remainder = text.split("\n", 1)
            if first_line.strip().lower() in {"text", "plaintext", ""}:
                text = remainder.strip()

    text = text.strip().strip("`\"'“”‘’")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = " ".join(lines)

    for prefix in ("Transcription:", "Text:", "OCR:", "The text is:"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
            break

    return text.strip().strip("`\"'“”‘’")


class Qwen3VLEngine:
    """Qwen3-VL Transformers inference implementation for AMD ROCm."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or os.getenv(
            "OCR_MODEL_ID", "Qwen/Qwen3-VL-8B-Instruct"
        )
        self.max_new_tokens = int(os.getenv("OCR_MAX_NEW_TOKENS", "64"))
        if not 1 <= self.max_new_tokens <= 256:
            raise ValueError("OCR_MAX_NEW_TOKENS must be between 1 and 256")

        self.min_pixels = int(os.getenv("OCR_MIN_PIXELS", str(224 * 224)))
        self.max_pixels = int(os.getenv("OCR_MAX_PIXELS", str(1024 * 1024)))
        if self.min_pixels <= 0 or self.max_pixels < self.min_pixels:
            raise ValueError("OCR pixel limits must be positive and max >= min")

        try:
            import torch
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Missing inference dependencies. Install /app/requirements.txt "
                "inside the mandated ROCm container."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("No supported GPU was detected; CPU inference is not allowed.")
        if getattr(torch.version, "hip", None) is None:
            raise RuntimeError(
                "This application requires an AMD ROCm/HIP PyTorch build, not CUDA PyTorch."
            )

        self.torch = torch
        self.device_name = torch.cuda.get_device_name(0)
        supports_bfloat16 = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        model_dtype = torch.bfloat16 if supports_bfloat16 else torch.float16

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        image_processor = getattr(self.processor, "image_processor", None)
        if image_processor is None:
            raise RuntimeError("Qwen3-VL processor does not expose an image_processor")
        image_processor.min_pixels = self.min_pixels
        image_processor.max_pixels = self.max_pixels

        self.model = AutoModelForMultimodalLM.from_pretrained(
            self.model_id,
            torch_dtype=model_dtype,
            device_map="auto",
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        print(
            f"[ocr] Loaded {self.model_id} on {self.device_name}; "
            f"HIP={torch.version.hip}; dtype={model_dtype}; "
            f"pixels={self.min_pixels}..{self.max_pixels}",
            flush=True,
        )

    def _generate(self, image: Image.Image, max_new_tokens: int) -> str:
        if not isinstance(image, Image.Image):
            raise TypeError("recognize() expects a PIL.Image.Image")

        inputs = self.processor.apply_chat_template(
            build_ocr_messages(image),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        # Preserve the full BatchFeature returned by the official model processor.
        inputs = inputs.to(self.model.device)

        with self.torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )

        prompt_length = inputs.input_ids.shape[-1]
        generated_text = self.processor.batch_decode(
            [generated_ids[0][prompt_length:]],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return clean_model_transcription(generated_text)

    def warmup(self) -> None:
        """Run a tiny inference before the worker announces readiness."""
        warmup_image = Image.new("RGB", (224, 224), color="black")
        started = time.perf_counter()
        self._generate(warmup_image, max_new_tokens=1)
        self.torch.cuda.synchronize()
        print(
            f"[ocr] Warm-up completed in {time.perf_counter() - started:.2f}s",
            flush=True,
        )

    def recognize(self, image: Image.Image) -> str:
        started = time.perf_counter()
        self.torch.cuda.synchronize()
        try:
            self.torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

        transcription = self._generate(image, max_new_tokens=self.max_new_tokens)
        self.torch.cuda.synchronize()
        elapsed = time.perf_counter() - started

        try:
            peak_reserved_gib = self.torch.cuda.max_memory_reserved() / (1024 ** 3)
            print(
                f"[ocr] inference={elapsed:.3f}s "
                f"peak_reserved={peak_reserved_gib:.2f}GiB",
                flush=True,
            )
        except Exception:
            # amd-smi remains the source of truth for the competition's sampled
            # VRAM gate; allocator metrics are only an additional diagnostic.
            print(f"[ocr] inference={elapsed:.3f}s", flush=True)

        return transcription
