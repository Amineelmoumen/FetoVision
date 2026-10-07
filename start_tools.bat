@echo off
rem Ouvre JupyterLab (notebooks) et MLflow (suivi des entrainements).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Environnement absent : lancez d'abord setup_windows.bat
  pause
  exit /b 1
)
if not exist "mlruns" mkdir mlruns
start "FetoVision - MLflow" cmd /k ".venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000"
start "FetoVision - Jupyter" cmd /k ".venv\Scripts\python.exe -m jupyterlab --notebook-dir=ai\notebooks"
timeout /t 8 /nobreak >nul
start "" http://127.0.0.1:5000
