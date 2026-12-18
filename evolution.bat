@echo off
cd /d "%~dp0"
py -3.12 -u evolve.py  %*
if errorlevel 1 pause
