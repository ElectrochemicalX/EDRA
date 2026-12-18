@echo off
title EDRA
REM Double-click to start EDRA (Windows).
REM The first start sets up a private Python environment (a few minutes) in
REM %LOCALAPPDATA%\EDRA\venv. It is kept outside the project folder because
REM some packages contain very deeply nested files, and inside a long folder path
REM (e.g. Downloads\...\project\project\) they exceed Windows' 260-character limit.
REM Supported Python versions: 3.12, 3.13, 3.14 (every package has a ready-made
REM Windows build for these; newer versions would need compiling, which fails).
REM "start_app.bat --setup-only" sets up / updates the environment, checks that
REM the packages load, and exits without starting the app (used by the tests).
cd /d "%~dp0"
set "PAUSE=pause"
set "SETUP_ONLY="
if /i "%~1"=="--setup-only" (
    set "SETUP_ONLY=1"
    set "PAUSE=rem"
)
set "APPDIR=%LOCALAPPDATA%\EDRA"
REM An environment set up before the app was named EDRA stays in use.
if not exist "%APPDIR%\venv" if exist "%LOCALAPPDATA%\CO2Analysis\venv" set "APPDIR=%LOCALAPPDATA%\CO2Analysis"
set "VENV=%APPDIR%\venv"
set "PY=%VENV%\Scripts\python.exe"
set "CHECK=import sys; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13),(3,14)) else 1)"

REM An environment made with an unsupported Python (e.g. 3.15) is rebuilt.
if not exist "%PY%" goto make_venv
"%PY%" -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto check_packages
echo The existing environment uses an unsupported Python version; rebuilding it.
rmdir /s /q "%VENV%"

:make_venv
echo Setting up for the first time. This takes a few minutes and happens only once.
for %%V in (3.13 3.12 3.14) do (
    if not exist "%PY%" (
        py -%%V -c "%CHECK%" >nul 2>&1 && py -%%V -m venv "%VENV%"
    )
)
if not exist "%PY%" (
    python -c "%CHECK%" >nul 2>&1 && python -m venv "%VENV%"
)
if not exist "%PY%" goto no_python
"%PY%" --version

:check_packages
fc /b requirements.txt "%VENV%\requirements.installed" >nul 2>&1
if not errorlevel 1 goto start
echo Installing the required packages...
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto install_failed
copy /y requirements.txt "%VENV%\requirements.installed" >nul

:start
if defined SETUP_ONLY goto setup_check
echo Starting EDRA. It opens in your web browser; keep this window open while you use it.
"%PY%" -m streamlit run app.py
%PAUSE%
exit /b 0

:setup_check
"%PY%" -c "import sys; sys.path.insert(0, 'engine'); import numpy, pandas, scipy, matplotlib, openpyxl, streamlit, plotly, reportlab, cvxopt, edra_pydrt; edra_pydrt._load_pydrt(); print('All packages load.')"
exit /b %errorlevel%

:no_python
echo.
echo No supported Python was found. This app needs Python 3.12, 3.13 or 3.14.
echo Install Python 3.13 from https://www.python.org/downloads/ (it can sit
echo alongside any other version you have), then double-click this file again.
%PAUSE%
exit /b 1

:install_failed
echo.
echo Installing the packages failed. Check the internet connection and try again.
echo If it keeps failing, send the messages above to whoever maintains this app.
echo To start the installation from scratch, delete the folder %VENV%
%PAUSE%
exit /b 1
