@echo off
setlocal
cd /d "%~dp0"
title FetoVision - API
if not exist ".venv\Scripts\python.exe" (
  echo Environnement absent : lancez d'abord setup_windows.bat
  pause
  exit /b 1
)
echo  API FetoVision        : http://127.0.0.1:8000
echo  Documentation de l'API : http://127.0.0.1:8000/docs
echo  (Ctrl+C pour arreter)
echo.
".venv\Scripts\python.exe" -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload --reload-dir backend --reload-dir core
pause
