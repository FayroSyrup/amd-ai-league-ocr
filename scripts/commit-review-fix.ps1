$ErrorActionPreference = 'Stop'

function Invoke-Git {
    param([Parameter(Mandatory = $true)][string[]]$Arguments)
    & git @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "git $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

$repoRoot = (& git rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $repoRoot) {
    throw 'Run this script from inside the amd-ai-league-ocr Git repository.'
}
Set-Location $repoRoot

$branch = (& git branch --show-current).Trim()
if ($branch -ne 'main') {
    throw "Expected branch 'main'; current branch is '$branch'. Switch to main before running this script."
}

$remote = (& git remote get-url origin 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $remote) {
    throw "Git remote 'origin' is missing. Add https://github.com/FayroSyrup/amd-ai-league-ocr.git first."
}

$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw "Project virtual environment not found at $python. Activate/create .venv first."
}

$testTemp = Join-Path $repoRoot '.venv\pytest-temp'
New-Item -ItemType Directory -Force -Path $testTemp | Out-Null
$env:TEMP = (Resolve-Path $testTemp).Path
$env:TMP = $env:TEMP
$baseTemp = Join-Path $env:TEMP 'review-fix-v2'
if (Test-Path $baseTemp) {
    Remove-Item -LiteralPath $baseTemp -Recurse -Force
}

Write-Host 'Running the complete local test suite...' -ForegroundColor Cyan
& $python -m pytest -q --basetemp $baseTemp
if ($LASTEXITCODE -ne 0) {
    throw "Tests failed (exit code $LASTEXITCODE). No commit was created."
}

Write-Host 'Checking whitespace errors...' -ForegroundColor Cyan
Invoke-Git @('diff', '--check')

$files = @(
    '.dockerignore',
    'Dockerfile',
    'README.md',
    'APPLY-REVIEW-FIX.md',
    'app/ocr_engine.py',
    'app/worker.py',
    'docs/architecture.md',
    'docs/commit-plan.md',
    'docs/evaluation.md',
    'tests/test_docker_contract.py',
    'tests/test_ocr_engine.py',
    'tools/benchmark_samples.py',
    'scripts/commit-review-fix.ps1'
)

Write-Host 'Staging the reviewed implementation files...' -ForegroundColor Cyan
Invoke-Git (@('add', '--') + $files)
Invoke-Git @('diff', '--cached', '--check')

$staged = (& git diff --cached --name-only)
if (-not $staged) {
    Write-Host 'No changes to commit. The review update may already be applied.' -ForegroundColor Yellow
    exit 0
}

Write-Host 'Creating one focused review-fix commit...' -ForegroundColor Cyan
Invoke-Git @('commit', '-m', 'fix: align Qwen3-VL with current Transformers API')

Write-Host 'Pushing immediately to origin/main...' -ForegroundColor Cyan
Invoke-Git @('push', 'origin', 'main')

Write-Host "`nLatest commit:" -ForegroundColor Green
Invoke-Git @('log', '-1', '--oneline', '--decorate')
Write-Host "`nWorking tree:" -ForegroundColor Green
Invoke-Git @('status', '--short')
Write-Host "`nReview update successfully pushed." -ForegroundColor Green
