@echo off
cd /d "%~dp0"
py -3.12 -u main.py speedrun %*
if errorlevel 1 pause
