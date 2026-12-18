@echo off
cd /d "%~dp0"
py -3.12 -u main.py speedtrain %*
if errorlevel 1 pause
