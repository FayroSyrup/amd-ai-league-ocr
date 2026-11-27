"""Qwen3-VL OCR adapter for AMD ROCm/PyTorch inference.

The model is initialized once by worker.py. This module intentionally imports
PyTorch and Transformers lazily so local Windows contract tests do not need a
GPU runtime or multi-gigabyte model dependencies.
"""

from __future__ import annotations

import base64
import os
from io import BytesIO
from typing import Protocol

from PIL import Image


OCR_INSTRUCTION = """Read and transcribe the visible text in this image for an OCR benchmark.
Return ONLY the transcription. Do not explain, summarize, label, translate, or
add markdown, quotation marks, confidence commentary, or text not present.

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
    """Encode a PIL image as a PNG data URL understood by Qwen3-VL."""
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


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

        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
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

        # Cap visual tokens to keep memory and per-image latency predictable.
        # 1024*1024 is a starting point; the cap must be benchmarked on the
        # actual 48-GiB competition GPU before final submission.
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=224 * 224,
            max_pixels=1024 * 1024,
        )
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=model_dtype,
            device_map="auto",
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        print(
            f"[ocr] Loaded {self.model_id} on {self.device_name}; "
            f"HIP={torch.version.hip}; dtype={model_dtype}",
            flush=True,
        )

    def recognize(self, image: Image.Image) -> str:
        if not isinstance(image, Image.Image):
            raise TypeError("recognize() expects a PIL.Image.Image")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_to_data_url(image)},
                    {"type": "text", "text": OCR_INSTRUCTION},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        # Qwen3-VL examples omit token_type_ids before generation.
        inputs.pop("token_type_ids", None)
        inputs = inputs.to(self.model.device)

        with self.torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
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
