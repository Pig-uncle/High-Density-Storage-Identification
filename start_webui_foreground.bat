@echo off
setlocal
chcp 65001 >nul

set "ROOT=%~dp0"
set "PY=%~dp0.venv_inventory\Scripts\python.exe"
set "APP=%~dp0code\inventory_reasoning_app\web_app.py"

if not exist "%PY%" (
  echo [错误] 找不到 Python 环境：
  echo %PY%
  if not defined WEBUI_NO_PAUSE pause
  exit /b 1
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ^
  "$listeners = @(netstat -ano -p tcp | Select-String ':7860\s+.*LISTENING\s+\d+\s*$');" ^
  "$pids = @($listeners | ForEach-Object { ($_.Line.Trim() -split '\s+')[-1] } | Select-Object -Unique);" ^
  "if ($pids.Count -gt 0) { Write-Host ('[重启] 检测到 7860 端口已有 WebUI 运行（PID：' + ($pids -join ', ') + '），正在停止旧进程以加载最新代码...'); Stop-Process -Id $pids -Force -ErrorAction Stop; for ($i = 0; $i -lt 20; $i++) { Start-Sleep -Milliseconds 250; if (-not (netstat -ano -p tcp | Select-String ':7860\s+.*LISTENING\s+\d+\s*$')) { exit 0 } }; Write-Host '[错误] 原 WebUI 进程未能释放 7860 端口。'; exit 1 }"
if errorlevel 1 (
  if not defined WEBUI_NO_PAUSE pause
  exit /b 1
)

for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "(tailscale ip -4 2>$null | Select-Object -First 1)"`) do set "TS_IP=%%I"
echo [启动] WebUI 前台模式：http://127.0.0.1:7860
if defined TS_IP echo [远程] Tailscale 访问：http://%TS_IP%:7860
echo [停止] 在本窗口按 Ctrl+C
cd /d "%ROOT%"
"%PY%" "%APP%" --host 0.0.0.0 --port 7860

if not defined WEBUI_NO_PAUSE pause
