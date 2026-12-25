@echo off
cd /d "%~dp0"
title PFA - Detection de somnolence - Webcam
python main.py --mode webcam
echo.
pause
