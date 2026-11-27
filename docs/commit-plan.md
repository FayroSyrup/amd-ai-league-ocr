# Commit and push plan

Commit 1 is already present on `main` in the user's repository:

```text
chore: initialize AMD AI League OCR project
```

Run `scripts/push-milestones.ps1` from the repository root to validate the project and create/push the remaining milestones one at a time. The script pushes after every successful commit and stops on the first failed test, commit or push.

Planned commits:

1. `feat: implement OCR input and output contract`
2. `feat: add challenge-specific text normalization`
3. `feat: integrate Qwen3-VL OCR engine`
4. `feat: add resident GPU inference worker`
5. `build: add mandated AMD ROCm container`
6. `docs: document architecture and evaluation requirements`

Do not use commit messages claiming GPU validation, hidden-set accuracy, or submission until those checks have actually been completed.

Follow-up review fix (after the initial seven commits):

```text
fix: align Qwen3-VL input and warm up resident worker
```
