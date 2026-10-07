@echo off
rem Ouvre un terminal avec l'environnement Python du projet active.
cd /d "%~dp0"
title FetoVision - terminal
if not exist ".venv\Scripts\activate.bat" (
  echo Environnement absent : lancez d'abord setup_windows.bat
  pause
  exit /b 1
)
if exist "%~dp0.tools\node\node.exe" set "PATH=%~dp0.tools\node;%PATH%"
cmd /k ".venv\Scripts\activate.bat && echo Environnement FetoVision active. Exemples : && echo   python scripts\check_env.py && echo   python -m fetovision_ai.train_segmentation data.source=synthetic train.epochs=2 && echo   python scripts\download_data.py"
