@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -Command "if ((Get-NetConnectionProfile -InterfaceIndex 9 -ErrorAction Stop).Name -notmatch '^Sirius( [0-9]+)?$') {exit 1}"
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe -X utf8 -m uvicorn experiments.sirius2:app --no-proxy-headers --ws none --host 10.82.208.147 --port 8767 --no-access-log
