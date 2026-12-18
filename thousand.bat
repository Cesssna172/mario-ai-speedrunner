@echo off
cd /d "%~dp0"
py -3.12 -u evolve.py --population 1000 %*
if errorlevel 1 pause
