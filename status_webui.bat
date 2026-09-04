@echo off
setlocal
chcp 65001 >nul

powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ^
  "$listeners = @(netstat -ano -p tcp | Select-String ':7860\s+.*LISTENING\s+\d+\s*$');" ^
  "if ($listeners.Count -eq 0) { Write-Host '[状态] WebUI 已停止，7860 端口未监听。'; exit 1 };" ^
  "$pids = @($listeners | ForEach-Object { ($_.Line.Trim() -split '\s+')[-1] } | Select-Object -Unique);" ^
  "Write-Host ('[状态] WebUI 正在运行，PID：' + ($pids -join ', '));" ^
  "Write-Host '[地址] http://127.0.0.1:7860'; exit 0"

set "RESULT=%ERRORLEVEL%"
if not defined WEBUI_NO_PAUSE pause
exit /b %RESULT%
