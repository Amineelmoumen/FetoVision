@echo off
setlocal
cd /d "%~dp0frontend"
title FetoVision - interface
rem Node.js portable installe par le setup si la version du systeme etait trop ancienne
if exist "%~dp0.tools\node\node.exe" set "PATH=%~dp0.tools\node;%PATH%"
if not exist "node_modules" (
  echo Dependances absentes : lancez d'abord setup_windows.bat
  pause
  exit /b 1
)
echo  Interface FetoVision : http://localhost:5173
echo  (Ctrl+C pour arreter)
echo.
call npm run dev
pause
