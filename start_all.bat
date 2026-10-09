@echo off
cd /d "%~dp0"
start "FetoVision - API" cmd /c "%~dp0start_backend.bat"
start "FetoVision - interface" cmd /c "%~dp0start_frontend.bat"
echo Ouverture de l'application dans le navigateur...
timeout /t 8 /nobreak >nul
start "" http://localhost:8501
