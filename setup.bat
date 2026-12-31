@echo off
:: Double-click this to install Photool. The work is in windows\setup.ps1.
title Photool setup
if not exist "%~dp0windows\setup.ps1" (
    echo.
    echo   The rest of Photool is not beside this file.
    echo   If you opened it from inside the ZIP: right-click the ZIP, choose
    echo   "Extract All", and run setup.bat from the extracted folder.
    echo.
    pause
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\setup.ps1" %*
set "CODE=%ERRORLEVEL%"
echo.
:: Kept open: double-clicked, the window would take the message with it.
if not "%CODE%"=="0" pause
exit /b %CODE%
