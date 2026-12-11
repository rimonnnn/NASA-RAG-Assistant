@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Python Launcher was not found. Install Python 3.12 and enable the Python Launcher.
    pause
    exit /b 1
)

py -3.12 --version >nul 2>nul
if errorlevel 1 (
    echo Python 3.12 was not found.
    echo Install Python 3.12 x64 from https://www.python.org/downloads/ then run this file again.
    pause
    exit /b 1
)

if not exist .venv\Scripts\python.exe (
    py -3.12 -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto failed
pip install -r requirements.txt
if errorlevel 1 goto failed

if not exist .env copy .env.example .env >nul

echo.
echo Setup complete. Add your API keys to the .env file, then run run_windows.bat.
pause
exit /b 0

:failed
echo.
echo Setup failed. Copy the error from this window and share it for troubleshooting.
pause
exit /b 1
