@echo off
cd /d "%~dp0"
pwsh.exe -NoProfile -Command "$ErrorActionPreference='Stop'; if ((Get-NetConnectionProfile -InterfaceIndex 9).Name -notmatch '^Sirius( [0-9]+)?$' -or !(Get-NetIPAddress -InterfaceIndex 9 -IPAddress '10.82.208.147')) {exit 1}"
if errorlevel 1 exit /b 1
set "MEMDEX_SNAPSHOT=family"
.venv\Scripts\python.exe -X utf8 -m experiments.ensure_search
if errorlevel 1 exit /b 1
set "MEMDEX_SNAPSHOT=expanded"
.venv\Scripts\python.exe -X utf8 -m experiments.ensure_search
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe -X utf8 -m uvicorn experiments.sirius_final:app --no-proxy-headers --ws none --host 10.82.208.147 --port 8773 --no-access-log
