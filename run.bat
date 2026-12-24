@echo off
REM One-click launcher for Windows
REM Options:
REM   run.bat              -> Open Web Booth in the browser (default)
REM   run.bat --app        -> Open a frameless Chrome/Edge window
REM   run.bat --desktop    -> Open the OpenCV desktop window
REM   run.bat --setup-only -> Install dependencies, download models and verify images
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

REM Default to --web unless a UI mode or --setup-only was specified.
set "DEFAULT_FLAG=--web"
for %%A in (%*) do (
    if /I "%%~A"=="--web" set "DEFAULT_FLAG="
    if /I "%%~A"=="--app" set "DEFAULT_FLAG="
    if /I "%%~A"=="--desktop" set "DEFAULT_FLAG="
    if /I "%%~A"=="--setup-only" set "DEFAULT_FLAG="
)

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0run.py" %DEFAULT_FLAG% %*
    goto :end
)

py -3 --version >nul 2>nul
if %ERRORLEVEL%==0 (
    py -3 "%~dp0run.py" %DEFAULT_FLAG% %*
    goto :end
)

python --version >nul 2>nul
if %ERRORLEVEL%==0 (
    python "%~dp0run.py" %DEFAULT_FLAG% %*
    goto :end
)

where uv >nul 2>nul
if %ERRORLEVEL%==0 (
    uv sync --python 3.12
    "%~dp0.venv\Scripts\python.exe" "%~dp0run.py" %DEFAULT_FLAG% %*
    goto :end
)

echo [setup] Python and uv were not found. Installing uv...
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv sync --python 3.12
"%~dp0.venv\Scripts\python.exe" "%~dp0run.py" %DEFAULT_FLAG% %*

:end
if %ERRORLEVEL% neq 0 (
    echo.
    echo Meme Booth exited with error code %ERRORLEVEL%.
    pause
)
endlocal
