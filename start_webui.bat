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
  "$restarted = $false;" ^
  "$listeners = @(netstat -ano -p tcp | Select-String ':7860\s+.*LISTENING\s+\d+\s*$');" ^
  "if ($listeners.Count -gt 0) {" ^
  "  $pids = @($listeners | ForEach-Object { ($_.Line.Trim() -split '\s+')[-1] } | Select-Object -Unique);" ^
  "  Write-Host ('[重启] 检测到 WebUI 正在运行（PID：' + ($pids -join ', ') + '），正在停止旧进程以加载最新代码...');" ^
  "  Stop-Process -Id $pids -Force -ErrorAction Stop;" ^
  "  $released = $false;" ^
  "  for ($i = 0; $i -lt 20; $i++) { Start-Sleep -Milliseconds 250; if (-not (netstat -ano -p tcp | Select-String ':7860\s+.*LISTENING\s+\d+\s*$')) { $released = $true; break } };" ^
  "  if (-not $released) { Write-Host '[错误] 原 WebUI 进程未能释放 7860 端口。'; exit 1 };" ^
  "  $restarted = $true;" ^
  "}" ^
  "$null = Start-Process -FilePath $env:WEBUI_PY -ArgumentList @($env:WEBUI_APP, '--host', '0.0.0.0', '--port', '7860') -WorkingDirectory $env:WEBUI_ROOT -WindowStyle Hidden -RedirectStandardOutput $env:WEBUI_STDOUT -RedirectStandardError $env:WEBUI_STDERR -PassThru;" ^
  "for ($i = 0; $i -lt 60; $i++) { Start-Sleep -Milliseconds 500; if (netstat -ano -p tcp | Select-String ':7860\s+.*LISTENING\s+\d+\s*$') { $tsIp = (tailscale ip -4 2>$null | Select-Object -First 1); if ($restarted) { Write-Host '[成功] WebUI 已自动重启并加载最新代码：http://127.0.0.1:7860' } else { Write-Host '[成功] WebUI 已启动：http://127.0.0.1:7860' }; if ($tsIp) { Write-Host ('[远程] Tailscale 访问：http://' + $tsIp.Trim() + ':7860') }; exit 0 } };" ^
  "Write-Host '[错误] WebUI 启动超时，请检查 outputs\webui_stderr.log'; exit 1"

if errorlevel 1 goto :failed
goto :done

:failed
if not defined WEBUI_NO_PAUSE pause
exit /b 1

:done
if not defined WEBUI_NO_PAUSE pause
exit /b 0
