@echo off
:: Lets phones and other computers at home through Windows Firewall to Photool.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\allow-network.ps1" %*
if errorlevel 1 pause
