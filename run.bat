@echo off
setlocal

:: Check for Python
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo Python not found. Install Python from the official website and add it to PATH.
    echo Download from: https://www.python.org/downloads/
    echo IMPORTANT: Check "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)

:: Check for FFmpeg
where ffmpeg >nul 2>nul
if %errorlevel% neq 0 (
    echo WARNING: FFmpeg not found in PATH. Audio conversion may fail.
    echo Download FFmpeg from: https://ffmpeg.org/download.html
    echo.
)

:: Create virtual environment if missing
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo Error creating venv. Check Python installation.
        pause
        exit /b 1
    )
)

:: Activate environment
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo Failed to activate virtual environment.
    pause
    exit /b 1
)

:: Install dependencies (only if requirements.txt exists and no "already installed" flag)
if exist "requirements.txt" (
    if not exist "venv\.installed" (
        echo Installing dependencies from requirements.txt...
        echo This may take several minutes on first run...
        pip install -r requirements.txt
        if %errorlevel% neq 0 (
            echo.
            echo ERROR: Failed to install dependencies.
            echo Common issues:
            echo   1. No internet connection - models require download
            echo   2. Firewall blocking Hugging Face access
            echo   3. Insufficient disk space (models require ~2GB)
            echo.
            echo Try running with administrator privileges if access is denied.
            pause
            exit /b 1
        )
        :: Create a marker to avoid reinstalling on every run
        type nul > venv\.installed
        echo.
        echo Dependencies installed successfully.
    ) else (
        echo Dependencies already installed.
    )
)

:: Check if models are downloaded
if not exist "pretrained_models\voxlingua107" (
    echo.
    echo NOTE: Language identification model will be downloaded on first run.
    echo This may take 5-10 minutes depending on your connection.
    echo Model size: ~85 MB
    echo.
)

:: Run the application
echo.
echo Starting app.py...
echo ========================================
python app.py
set APP_EXIT_CODE=%ERRORLEVEL%
echo ========================================
echo.

if %APP_EXIT_CODE% neq 0 (
    echo Application exited with error code: %APP_EXIT_CODE%
    echo Check log.txt for detailed error messages.
    echo.
    echo Common issues:
    echo   1. Model download failed - check internet connection
    echo   2. No audio files in the application directory
    echo   3. FFmpeg not installed - required for M4A conversion
    echo.
) else (
    echo Application completed successfully!
)

:: Pause so that the user sees the result (even if app.py exits with error)
pause
exit /b %APP_EXIT_CODE%
