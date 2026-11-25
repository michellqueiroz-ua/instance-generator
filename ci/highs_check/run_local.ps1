# Local HiGHS check of the exact model (replaces the GitHub Actions workflow).
# Creates or reuses a venv in ci\highs_check\.venv (ignored by git), installs the pinned numpy and scipy,
# runs test_highs_part05.py and prints PASS or FAIL with the wall time.
# Usage (from the repository root):  powershell -ExecutionPolicy Bypass -File ci\highs_check\run_local.ps1
$ErrorActionPreference = "Continue"   # native stderr must not abort the script (PowerShell 5.1)
$here = $PSScriptRoot
$venv = Join-Path $here ".venv"
$py = Join-Path $venv "Scripts\python.exe"

if (-not (Test-Path $py)) {
    $made = $false
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.13 -m venv $venv
        if ($LASTEXITCODE -eq 0) { $made = $true } else { & py -3 -m venv $venv; $made = ($LASTEXITCODE -eq 0) }
    }
    if (-not $made) { & python -m venv $venv; $made = ($LASTEXITCODE -eq 0) }
    if (-not $made) { Write-Output "FAIL: could not create the venv in $venv"; exit 1 }
}
& $py -m pip install --quiet --no-cache-dir --disable-pip-version-check numpy==2.5.0 scipy==1.18.0
if ($LASTEXITCODE -ne 0) { Write-Output "FAIL: pip install of numpy==2.5.0 scipy==1.18.0 failed"; exit 1 }
$ver = & $py -c "import sys, numpy, scipy; print('Python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
Write-Output $ver

$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $py (Join-Path $here "test_highs_part05.py")
$code = $LASTEXITCODE
$sw.Stop()
$sec = [math]::Round($sw.Elapsed.TotalSeconds, 1)
if ($code -eq 0) { Write-Output "PASS ($sec s)" } else { Write-Output "FAIL ($sec s, exit code $code)" }
exit $code
