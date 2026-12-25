@echo off
cd /d "%~dp0"
python main.py --mode baseline --fast --no-sound || goto erreur
python collecte.py || goto erreur
python main.py --extract-features --metrics-dir data/mesures --train || goto erreur
python evaluation.py || goto erreur
python demo.py || goto erreur
start "" "evaluation\index.html"
exit /b 0
:erreur
echo Echec de la generation. Consultez le message ci-dessus.
pause
exit /b 1
