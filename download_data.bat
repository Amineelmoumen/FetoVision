@echo off
setlocal
cd /d "%~dp0"
title FetoVision - donnees publiques
if not exist ".venv\Scripts\python.exe" (
  echo Environnement absent : lancez d'abord setup_windows.bat
  pause
  exit /b 1
)
echo  Telechargement de HC18, FETAL_PLANES_DB et du jeu africain (environ 2,3 Go).
echo  Le telechargement reprend la ou il s'est arrete si vous relancez ce script.
echo.
".venv\Scripts\python.exe" scripts\download_data.py %*
pause
