@echo off
:: Change the photo folder, network access and the other first-run answers, in the browser.
if not exist "%USERPROFILE%\photool-env\venv\Scripts\pythonw.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
start "" /D "%~dp0backend" "%USERPROFILE%\photool-env\venv\Scripts\pythonw.exe" "%~dp0backend\serve.py" --background --setup
