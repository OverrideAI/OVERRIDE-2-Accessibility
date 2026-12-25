@echo off
setlocal
cd /d "%~dp0"
title OVERRIDE - Setup & Launch

set "OVR_EXE=%~dp0Override.exe"

if not exist "%OVR_EXE%" (
    echo Preparing Override.exe ^(one-time setup^)...
    echo.
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0internal\build.ps1"
    if errorlevel 1 (
        echo.
        echo Setup could not finish. Please check the message above.
        pause
        exit /b 1
    )
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -Command "try { Start-Process -FilePath $env:OVR_EXE -Verb RunAs } catch { Start-Process -FilePath $env:OVR_EXE }"
exit /b 0
