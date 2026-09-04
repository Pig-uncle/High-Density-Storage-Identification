$RepoRoot = (Resolve-Path $PSScriptRoot).Path
while ($RepoRoot -and -not (Test-Path (Join-Path $RepoRoot ".venv_inventory"))) {
  $Parent = Split-Path -Parent $RepoRoot
  if ($Parent -eq $RepoRoot) {
    break
  }
  $RepoRoot = $Parent
}
$env:INVENTORY_REPO_ROOT = $RepoRoot
$NativeCache = Join-Path $env:TEMP "inventory_count_native_cache"
$env:PADDLE_PDX_CACHE_HOME = Join-Path $NativeCache "paddlex"
$env:USERPROFILE = Join-Path $NativeCache "userprofile"
$env:HOME = $env:USERPROFILE
$env:YOLO_CONFIG_DIR = Join-Path $RepoRoot ".cache\ultralytics"
$env:MPLCONFIGDIR = Join-Path $RepoRoot ".cache\matplotlib"
$env:LOCALAPPDATA = Join-Path $RepoRoot ".cache\localappdata"
$env:HF_HOME = Join-Path $NativeCache "huggingface"
$env:TRANSFORMERS_CACHE = Join-Path $NativeCache "huggingface\transformers"
$env:HF_HUB_CACHE = Join-Path $NativeCache "huggingface\hub"
$env:PYTHONDONTWRITEBYTECODE = "1"
New-Item -ItemType Directory -Force -Path $env:PADDLE_PDX_CACHE_HOME | Out-Null
New-Item -ItemType Directory -Force -Path $env:USERPROFILE | Out-Null
New-Item -ItemType Directory -Force -Path $env:YOLO_CONFIG_DIR | Out-Null
New-Item -ItemType Directory -Force -Path $env:MPLCONFIGDIR | Out-Null
New-Item -ItemType Directory -Force -Path $env:LOCALAPPDATA | Out-Null
New-Item -ItemType Directory -Force -Path $env:HF_HOME | Out-Null
New-Item -ItemType Directory -Force -Path $env:TRANSFORMERS_CACHE | Out-Null
New-Item -ItemType Directory -Force -Path $env:HF_HUB_CACHE | Out-Null

$VenvRoot = Join-Path $RepoRoot ".venv_inventory"
$VenvScripts = Join-Path $VenvRoot "Scripts"
$ActivateScript = Join-Path $VenvScripts "Activate.ps1"
if (Test-Path $ActivateScript) {
  & $ActivateScript
} else {
  $env:VIRTUAL_ENV = $VenvRoot
  if (-not $env:_OLD_INVENTORY_PATH) {
    $env:_OLD_INVENTORY_PATH = $env:PATH
  }
  $env:PATH = "$VenvScripts;$env:PATH"
  function global:deactivate {
    if ($env:_OLD_INVENTORY_PATH) {
      $env:PATH = $env:_OLD_INVENTORY_PATH
      Remove-Item Env:\_OLD_INVENTORY_PATH -ErrorAction SilentlyContinue
    }
    Remove-Item Env:\VIRTUAL_ENV -ErrorAction SilentlyContinue
    Remove-Item Function:\deactivate -ErrorAction SilentlyContinue
  }
  Write-Host "Activated inventory venv: $VenvRoot"
}
