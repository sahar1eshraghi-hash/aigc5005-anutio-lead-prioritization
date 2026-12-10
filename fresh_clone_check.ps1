# Sonam's fresh-clone check. Usage (from any folder):
#   powershell -ExecutionPolicy Bypass -File fresh_clone_check.ps1 -Branch main -DataDir "C:\path\to\Olist-AIGC5005"
param(
  [string]$Repo = "https://github.com/sahar1eshraghi-hash/aigc5005-anutio-lead-prioritization.git",
  [string]$Branch = "main",
  [Parameter(Mandatory = $true)][string]$DataDir
)
$ErrorActionPreference = "Stop"
$work = Join-Path $env:TEMP ("fresh-clone-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
git clone --branch $Branch $Repo $work
Set-Location $work
conda env create -f environment.yml -n aigc5005-fresh --yes
function Run($cmd) { Write-Host ">> $cmd"; conda run -n aigc5005-fresh --no-capture-output powershell -Command $cmd; if ($LASTEXITCODE) { throw "FAILED: $cmd" } }
Run "python -B olist_checkpoint.py `"$DataDir`""      # expect 8,000 / 842 / 7,158 / 1 / 7,999 / 554
Run "python -m ruff format --check ."
Run "python -m ruff check ."
Run "python -m pytest"
Run "python -B pytorch_model.py `"$DataDir`" --as-of 2018-04-01"
Write-Host "Fresh-clone check passed in $work"
