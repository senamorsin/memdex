@echo off
cd /d "%~dp0"
if not exist run\final\index.json (
 .venv\Scripts\python.exe -X utf8 -m experiments.build_final
 if errorlevel 1 exit /b 1
)
.venv\Scripts\python.exe -X utf8 -m experiments.ensure_search
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe -X utf8 -m uvicorn src.final_app:app --host 127.0.0.1 --port 8772 --no-access-log --no-proxy-headers --ws none
