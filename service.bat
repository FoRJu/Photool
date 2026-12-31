@echo off
:: Run Photool from the moment Windows starts, before anyone signs in:
::   service.bat install | remove | start | stop | status
:: Double-clicked, it asks. To start it when you sign in instead, see startup.bat.
setlocal
set "ACTION=%~1"
if not "%ACTION%"=="" goto run
echo.
echo   Start Photool with Windows, before anyone signs in?
echo.
echo     1  Yes, set it up
echo     2  No longer
echo     3  Just tell me whether it is set up
echo.
choice /c 123 /n /m "  Press 1, 2 or 3: "
if errorlevel 3 (set "ACTION=status") else if errorlevel 2 (set "ACTION=remove") else set "ACTION=install"
set "ASKED=1"
:run
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\service.ps1" %ACTION%
set "CODE=%ERRORLEVEL%"
if defined ASKED pause
exit /b %CODE%
