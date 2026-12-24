@echo off
setlocal
cd /d "%~dp0"
set "MEMDEX_STAND_MODEL=fast"
set "MEMDEX_STAND_CATALOGUE=..\personal-test-catalogue"
set "MEMDEX_MANIFEST=c2d95dcc0ad70fa42d3ebe792204f64f52b1535ac07d867511052c1fdb4c7ed7"
set "OPENBLAS_NUM_THREADS=1"
echo http://127.0.0.1:8766/
.venv\Scripts\python.exe -X utf8 -m uvicorn experiments.stand:app --host 127.0.0.1 --port 8766 --no-access-log
if errorlevel 1 pause
