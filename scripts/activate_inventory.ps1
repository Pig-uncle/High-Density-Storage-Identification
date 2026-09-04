$RepoRoot = Split-Path -Parent $PSScriptRoot
$ActivateScript = Join-Path $RepoRoot "code\inventory_count_app\scripts\activate_inventory.ps1"
. $ActivateScript
