# Evaluation checklist

## Contract

- [ ] `/app/app.py` exists and accepts `--input-image <path>`.
- [ ] `/app/requirements.txt` exists.
- [ ] The output is `/app/output/<input_stem>_output.json`.
- [ ] JSON contains a string `text` field.
- [ ] PNG, JPEG and TIFF are accepted.
- [ ] Multiline sign text is top-to-bottom, joined by one space.
- [ ] US plate banners/slogans are excluded; Chinese registration province characters are retained.

## Container and GPU

- [ ] The final image starts from the exact mandated ROCm base image.
- [ ] Base layer identity is preserved; no squash/flatten operation is used.
- [ ] The image is publicly pullable without credentials.
- [ ] No secrets or credentials are embedded in source or image.
- [ ] Actual AMD ROCm/HIP GPU use is confirmed; CPU fallback is rejected.
- [ ] Peak VRAM is between 1 GiB and 48 GiB, applying the brief's stated 1% upper tolerance.
- [ ] Startup is <= 10 minutes.
- [ ] Every image completes within 30 seconds.
- [ ] All ten images complete within 10 minutes.
- [ ] Uncompressed image size is <= 60 GiB.

## Harness compatibility

- [ ] LabLab confirms the container stays alive between per-image script invocations.
- [ ] LabLab confirms the resident local Unix-socket worker is compatible with its harness.
- [ ] The evaluator does not override the Docker command or replace the main process.

## Accuracy

- [ ] Run the ten supplied examples as diagnostics (they are not the hidden evaluation set).
- [ ] Do not hardcode sample outputs.
- [ ] Record exact model version, processor pixel cap, output and latency for each sample.
- [ ] Test difficult conditions: glare, blur, motion blur, low light, skew and Chinese characters.
- [ ] Do not report accuracy or confidence values that were not measured/calibrated.

Passing Windows unit tests proves only local contract/helper behavior. It does not satisfy the AMD GPU, VRAM, Docker or hidden-set accuracy requirements.
