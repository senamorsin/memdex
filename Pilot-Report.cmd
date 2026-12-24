@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -X utf8 experiments\pilot_report.py
pause
