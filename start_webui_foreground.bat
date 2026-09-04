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

powershell.exe -NoProfile -Command ^
  "if (netstat -ano -p tcp | Select-String ':7860\s+.*LISTENING\s+\d+\s*$') { Write-Host '[错误] 7860 端口已有 WebUI 在运行，请先执行 stop_webui.bat'; exit 1 }"
if errorlevel 1 (
  if not defined WEBUI_NO_PAUSE pause
  exit /b 1
)

echo [启动] WebUI 前台模式：http://127.0.0.1:7860
echo [停止] 在本窗口按 Ctrl+C
cd /d "%ROOT%"
"%PY%" "%APP%" --host 127.0.0.1 --port 7860

if not defined WEBUI_NO_PAUSE pause
