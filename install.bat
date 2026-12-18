@echo off
cd /d "%~dp0"
py -3.12 -m pip install --no-cache-dir -r requirements.txt
if errorlevel 1 goto failed
py -3.12 -m pytest -q
if errorlevel 1 goto failed
exit /b 0
:failed
pause
exit /b 1
