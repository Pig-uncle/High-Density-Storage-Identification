@echo off
setlocal
chcp 65001 >nul

powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ^
  "$lines = @(netstat -ano -p tcp | Select-String ':7860\s+.*LISTENING\s+\d+\s*$');" ^
  "$pids = @($lines | ForEach-Object { ($_.Line.Trim() -split '\s+')[-1] } | Select-Object -Unique);" ^
  "if ($pids.Count -eq 0) { Write-Host '[提示] WebUI 当前没有运行。'; exit 0 };" ^
  "Write-Host ('[停止] WebUI 进程 PID：' + ($pids -join ', '));" ^
  "Stop-Process -Id $pids -Force -ErrorAction Stop;" ^
  "for ($i = 0; $i -lt 20; $i++) { Start-Sleep -Milliseconds 250; if (-not (netstat -ano -p tcp | Select-String ':7860\s+.*LISTENING\s+\d+\s*$')) { Write-Host '[成功] WebUI 已停止。'; exit 0 } };" ^
  "Write-Host '[错误] 7860 端口仍在监听。'; exit 1"

set "RESULT=%ERRORLEVEL%"
if not defined WEBUI_NO_PAUSE pause
exit /b %RESULT%
