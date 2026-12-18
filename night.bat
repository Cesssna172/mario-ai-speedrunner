@echo off
cd /d "%~dp0"
py -3.12 -u main.py train --hours 8 %*
if errorlevel 1 pause
