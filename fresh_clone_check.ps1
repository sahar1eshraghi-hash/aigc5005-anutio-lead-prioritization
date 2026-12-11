# Sonam's fresh-clone check. Usage (from any folder), naming a branch that exists on GitHub.
# Before the merge, use sonam-pytorch, which has the environment files:
#   powershell -ExecutionPolicy Bypass -File fresh_clone_check.ps1 -Branch sonam-pytorch -DataDir "C:\path\to\Olist-AIGC5005"
param(
  [string]$Repo = "https://github.com/sahar1eshraghi-hash/aigc5005-anutio-lead-prioritization.git",
  [Parameter(Mandatory = $true)][string]$Branch,
  [Parameter(Mandatory = $true)][string]$DataDir
)
$ErrorActionPreference = "Stop"
git ls-remote --exit-code --heads $Repo $Branch | Out-Null
if ($LASTEXITCODE) { throw "Branch '$Branch' does not exist on GitHub. Run: git ls-remote --heads $Repo" }

# A new, uniquely named folder and Conda environment, so no existing one is touched.
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$work = Join-Path $env:TEMP "fresh-clone-$stamp"
$envName = "aigc5005-fresh-$stamp"
conda env list | Select-String -SimpleMatch " $envName " | ForEach-Object { throw "Environment $envName already exists" }

git clone --branch $Branch $Repo $work
Set-Location $work
conda env create -f environment.yml -n $envName --yes
# Use the new environment's own python.exe directly. Starting a new PowerShell can run a
# profile that switches back to (base), which is how base Python ended up running the tests.
$py = (conda run -n $envName python -c "import sys; print(sys.executable)").Trim()
if (-not (Test-Path $py)) { throw "Could not find python.exe for environment $envName" }
Write-Host "Using $py"
function Run([string[]]$PyArgs) {
  Write-Host ">> python $($PyArgs -join ' ')"
  & $py @PyArgs
  if ($LASTEXITCODE) { throw "FAILED: python $($PyArgs -join ' ')" }
}
Run @("-c", "import sys, torch; print(sys.executable, 'torch', torch.__version__)")
Run @("-B", "olist_checkpoint.py", $DataDir)      # expect 8,000 / 842 / 7,158 / 1 / 7,999 / 554
Run @("-m", "ruff", "format", "--check", ".")
Run @("-m", "ruff", "check", ".")
Run @("-m", "pytest")
Run @("-B", "pytorch_model.py", $DataDir, "--as-of", "2018-04-01")
Write-Host "Fresh-clone check passed in $work using environment $envName"
Write-Host "When finished, remove only this temporary environment with: conda env remove -n $envName --yes"
