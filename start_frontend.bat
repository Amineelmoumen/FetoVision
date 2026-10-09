@echo off
setlocal
cd /d "%~dp0frontend"
title FetoVision - interface
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Environnement absent : lancez d'abord setup_windows.bat
  pause
  exit /b 1
)
echo  Interface FetoVision (Streamlit) : http://localhost:8501
echo  L'API doit tourner en parallele : start_backend.bat
echo  (Ctrl+C pour arreter)
echo.
"%~dp0.venv\Scripts\python.exe" -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
pause
