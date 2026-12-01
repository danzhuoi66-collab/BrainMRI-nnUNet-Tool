@echo off
setlocal
title BrainMRI nnU-Net v2 Tool Launcher
echo ============================================================
echo   BrainMRI nnU-Net v2 Tool - Windows Launcher
echo ============================================================
echo.
if not exist "%~dp0brainmri_nnunet_tool.py" (
    echo [ERROR] Cannot find brainmri_nnunet_tool.py!
    echo Please EXTRACT / UNZIP the whole zip file first, then double-click.
    echo.
    pause
    exit /b 1
)
set "PY_EXE="
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY_EXE=%USERPROFILE%\anaconda3\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\miniconda3\python.exe" set "PY_EXE=%USERPROFILE%\miniconda3\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\miniforge3\python.exe" set "PY_EXE=%USERPROFILE%\miniforge3\python.exe"
if not defined PY_EXE if exist "C:\ProgramData\anaconda3\python.exe" set "PY_EXE=C:\ProgramData\anaconda3\python.exe"
if not defined PY_EXE if exist "C:\ProgramData\miniconda3\python.exe" set "PY_EXE=C:\ProgramData\miniconda3\python.exe"
if not defined PY_EXE if exist "D:\anaconda3\python.exe" set "PY_EXE=D:\anaconda3\python.exe"
if not defined PY_EXE if exist "D:\miniconda3\python.exe" set "PY_EXE=D:\miniconda3\python.exe"
if not defined PY_EXE (
    for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
        if exist "%%~fD\python.exe" set "PY_EXE=%%~fD\python.exe"
    )
)
if not defined PY_EXE set "PY_EXE=python"
echo Using Python: %PY_EXE%
echo Starting GUI window...
echo.
"%PY_EXE%" "%~dp0brainmri_nnunet_tool.py"
echo.
echo Program exited with code %ERRORLEVEL%.
pause
