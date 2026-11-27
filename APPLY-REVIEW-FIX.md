# Apply the Match 2 Qwen3-VL review update

This archive is a complete source snapshot for the Match 2 project. Apply it over the existing local repository; do **not** delete `.git`.

From PowerShell:

```powershell
Set-Location D:\RWZ\amd-ai-league-ocr
Expand-Archive -LiteralPath "$HOME\Downloads\amd-ai-league-ocr-reviewed-update-v2.zip" -DestinationPath (Get-Location).Path -Force
```

The update includes:

- Qwen3-VL image message schema using `{"type":"image","url":...}`.
- Current Hugging Face Qwen3-VL loading API: `AutoProcessor` + `AutoModelForMultimodalLM`.
- Image pixel limits configured on `processor.image_processor`.
- Full processor output preserved for `generate()`; no speculative removal of model inputs.
- Resident worker warm-up before its socket becomes ready.
- Per-image timing and VRAM allocator diagnostics.
- Docker health check and public-sample benchmark utility.

Run `scripts/commit-review-fix.ps1` from the project root. It redirects pytest temp files to `.venv` on the D: drive, runs the complete tests, checks whitespace, creates one review-fix commit, and pushes it to `origin/main`.

Expected local test result: **41 passed**. These tests do not prove real OCR accuracy, ROCm operation, GPU VRAM compliance, Docker startup time, or compatibility with LabLab's evaluation harness.
