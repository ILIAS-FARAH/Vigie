@echo off
cd /d "%~dp0"
title Vigie - Tableau de bord
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -B dashboard.py
if errorlevel 1 pause
