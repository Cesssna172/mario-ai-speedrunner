@echo off
cd /d "%~dp0"
py -3.12 -u evolve.py --replay crowd --playback-speed 1 %*
if errorlevel 1 pause
