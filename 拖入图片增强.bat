@echo off
rem ---------------------------------------------------------------------------
rem  Signature Photo Enhancer - drag & drop launcher
rem  Drag one or more images (or a whole folder) onto this file.
rem  Output goes to a subfolder named "_enhanced".
rem ---------------------------------------------------------------------------
chcp 65001 >nul 2>nul
setlocal
title Signature Enhancer

cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo.
    echo  [!] Python 3 was not found on this computer.
    echo      1. Install Python 3.9+ from https://www.python.org/downloads/
    echo      2. During setup tick "Add python.exe to PATH"
    echo      3. Then run this file again.
    echo.
    pause
    exit /b 1
)

%PY% -c "import cv2, numpy, PIL" >nul 2>nul
if errorlevel 1 (
    echo  [i] First run - installing opencv-python / numpy / pillow ...
    %PY% -m pip install --disable-pip-version-check --quiet opencv-python numpy pillow
    %PY% -c "import cv2, numpy, PIL" >nul 2>nul
    if errorlevel 1 (
        echo.
        echo  [!] Could not install the required packages. Please run:
        echo      %PY% -m pip install opencv-python numpy pillow
        echo.
        pause
        exit /b 1
    )
)

set "SIG_OPEN=1"
set "SIG_DEBUG=1"
%PY% "%cd%\enhance_signature.py" --sheet %*

if errorlevel 1 (
    echo.
    echo  [!] Some files failed. See the messages above.
    pause
    exit /b 1
)

rem keep the window open when launched by double-click (no dropped files)
if "%~1"=="" pause
exit /b 0
