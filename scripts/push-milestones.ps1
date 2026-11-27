$ErrorActionPreference = "Stop"

function Run-Tests {
    param([Parameter(Mandatory = $true)][string[]]$TestPaths)
    & python -m pytest -q $TestPaths
    if ($LASTEXITCODE -ne 0) {
        throw "Tests failed: $($TestPaths -join ', ')"
    }
}

function Commit-And-Push {
    param(
        [Parameter(Mandatory = $true)][string]$Message,
        [Parameter(Mandatory = $true)][string[]]$Files
    )

    & git add -- $Files
    if ($LASTEXITCODE -ne 0) { throw "git add failed for: $Message" }

    & git diff --cached --check
    if ($LASTEXITCODE -ne 0) { throw "Whitespace check failed before: $Message" }

    & git diff --cached --quiet
    if ($LASTEXITCODE -eq 0) {
        Write-Host "No new staged changes for '$Message'." -ForegroundColor Yellow
    }
    else {
        & git commit -m $Message
        if ($LASTEXITCODE -ne 0) { throw "git commit failed: $Message" }
    }

    # Always push, even when no new commit was needed. This makes reruns safe
    # if a previous push failed after a local commit was created.
    & git push origin main
    if ($LASTEXITCODE -ne 0) { throw "git push failed after milestone: $Message" }
    Write-Host "Pushed milestone: $Message" -ForegroundColor Green
}

$repoRoot = (& git rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $repoRoot) {
    throw "Run this script from inside the amd-ai-league-ocr Git repository."
}
Set-Location $repoRoot

$branch = (& git branch --show-current).Trim()
if ($LASTEXITCODE -ne 0 -or $branch -ne "main") {
    throw "Expected branch 'main', found '$branch'. Switch to main before continuing."
}

$remote = (& git remote get-url origin 2>$null).Trim()
if ($LASTEXITCODE -ne 0 -or $remote -notmatch "FayroSyrup/amd-ai-league-ocr(\.git)?$") {
    throw "The origin remote is not https://github.com/FayroSyrup/amd-ai-league-ocr.git. Current: $remote"
}

& git diff --cached --quiet
if ($LASTEXITCODE -ne 0) {
    throw "You have staged changes. Review or unstage them before running this script."
}

Write-Host "Repository: $repoRoot" -ForegroundColor Cyan
Write-Host "Remote: $remote" -ForegroundColor Cyan
Write-Host "Running all local tests before creating commits..." -ForegroundColor Cyan
Run-Tests -TestPaths @("tests")

# Commit 2: evaluator interface, image loading and output contract.
Run-Tests -TestPaths @("tests/test_contract.py", "tests/test_image_utils.py")
Commit-And-Push -Message "feat: implement OCR input and output contract" -Files @(
    "app/__init__.py", "app/app.py", "app/contract.py", "app/image_utils.py",
    "app/worker_client.py", "tests/test_contract.py", "tests/test_image_utils.py"
)

# Commit 3: exact comparison normalization helper.
Run-Tests -TestPaths @("tests/test_normalization.py")
Commit-And-Push -Message "feat: add challenge-specific text normalization" -Files @(
    "app/normalization.py", "tests/test_normalization.py"
)

# Commit 4: model adapter and response cleanup.
Run-Tests -TestPaths @("tests/test_ocr_engine.py")
Commit-And-Push -Message "feat: integrate Qwen3-VL OCR engine" -Files @(
    "app/ocr_engine.py", "tests/test_ocr_engine.py"
)

# Commit 5: long-lived model worker.
Run-Tests -TestPaths @("tests/test_worker.py")
Commit-And-Push -Message "feat: add resident GPU inference worker" -Files @(
    "app/worker.py", "app/start_worker.sh", "tests/test_worker.py"
)

# Commit 6: official base image and inference dependencies.
Run-Tests -TestPaths @("tests/test_docker_contract.py")
Commit-And-Push -Message "build: add mandated AMD ROCm container" -Files @(
    "Dockerfile", ".dockerignore", "requirements.txt", "tests/test_docker_contract.py"
)

# Commit 7: documentation, line-ending policy and this reproducible script.
Run-Tests -TestPaths @("tests")
Commit-And-Push -Message "docs: document architecture and evaluation requirements" -Files @(
    "README.md", ".gitattributes", "docs/architecture.md", "docs/evaluation.md",
    "docs/commit-plan.md", "scripts/push-milestones.ps1"
)

Write-Host "Final commit history:" -ForegroundColor Cyan
& git log --oneline --decorate -8
if ($LASTEXITCODE -ne 0) { throw "Could not read Git history." }
Write-Host "Final working-tree status:" -ForegroundColor Cyan
& git status
if ($LASTEXITCODE -ne 0) { throw "Could not read Git status." }
Write-Host "All applicable milestones have been pushed." -ForegroundColor Green
