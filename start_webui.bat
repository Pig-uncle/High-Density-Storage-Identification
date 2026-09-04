@echo off
setlocal
chcp 65001 >nul

set "WEBUI_ROOT=%~dp0"
set "WEBUI_PY=%~dp0.venv_inventory\Scripts\python.exe"
set "WEBUI_APP=%~dp0code\inventory_reasoning_app\web_app.py"
set "WEBUI_STDOUT=%~dp0outputs\webui_stdout.log"
set "WEBUI_STDERR=%~dp0outputs\webui_stderr.log"

if not exist "%WEBUI_PY%" (
  echo [错误] 找不到 Python 环境：
  echo %WEBUI_PY%
  goto :failed
)

if not exist "%~dp0outputs" mkdir "%~dp0outputs"

powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ^
  "$listener = @(netstat -ano -p tcp | Select-String ':7860\s+.*LISTENING\s+\d+\s*$');" ^
  "if ($listener) { Write-Host '[提示] WebUI 已经在运行：http://127.0.0.1:7860'; exit 0 };" ^
  "$null = Start-Process -FilePath $env:WEBUI_PY -ArgumentList @($env:WEBUI_APP, '--host', '127.0.0.1', '--port', '7860') -WorkingDirectory $env:WEBUI_ROOT -WindowStyle Hidden -RedirectStandardOutput $env:WEBUI_STDOUT -RedirectStandardError $env:WEBUI_STDERR -PassThru;" ^
  "for ($i = 0; $i -lt 60; $i++) { Start-Sleep -Milliseconds 500; if (netstat -ano -p tcp | Select-String ':7860\s+.*LISTENING\s+\d+\s*$') { Write-Host '[成功] WebUI 已启动：http://127.0.0.1:7860'; exit 0 } };" ^
  "Write-Host '[错误] WebUI 启动超时，请检查 outputs\webui_stderr.log'; exit 1"

if errorlevel 1 goto :failed
goto :done

:failed
if not defined WEBUI_NO_PAUSE pause
exit /b 1

:done
if not defined WEBUI_NO_PAUSE pause
exit /b 0
