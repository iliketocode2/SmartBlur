# SmartBlur environment setup (Windows).
#
# Note: Smart App Control blocks unsigned interpreters, including uv-managed
# Python builds. Build the venv from a signed python.org install instead.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$candidates = @(
    "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
)
$basePython = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $basePython) { throw "Install Python 3.11-3.13 from python.org first." }
Write-Host "Using base interpreter: $basePython"

if (-not (Test-Path .venv)) { & $basePython -m venv .venv }
$py = Join-Path $root ".venv\Scripts\python.exe"

if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python $py -r requirements.txt
} else {
    & $py -m pip install --upgrade pip
    & $py -m pip install -r requirements.txt
}

& $py scripts\download_models.py
& $py scripts\export_text_model.py
& $py scripts\check_env.py
