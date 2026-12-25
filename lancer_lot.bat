@echo off
cd /d "%~dp0"
title PFA - Detection de somnolence - Lot des 4 videos
python main.py --mode batch
echo.
pause
