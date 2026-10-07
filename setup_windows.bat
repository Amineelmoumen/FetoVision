@echo off
setlocal
cd /d "%~dp0"
title FetoVision - installation
echo.
echo  FetoVision - installation de l'environnement de developpement
echo  Duree : 10 a 40 minutes selon la connexion (PyTorch CUDA pese environ 3 Go).
echo  Journal detaille : logs\setup.log
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_windows.ps1" %*
set "CODE=%ERRORLEVEL%"
echo.
if "%CODE%"=="0" (
  echo  [OK] Environnement pret. Rapport : logs\check_env.txt
  echo  Lancez start_all.bat pour ouvrir l'application.
) else (
  echo  [ECHEC] Code %CODE%. Consultez logs\setup.log puis relancez ce script.
)
echo.
pause
exit /b %CODE%
