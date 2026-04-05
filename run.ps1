# Скрипт PowerShell для запуска утилиты
# Запускать: .\run.ps1 или правой кнопкой → "Выполнить с помощью PowerShell"

# Функция для проверки ошибок
function Test-CommandResult {
    param($exitCode, $errorMessage)
    if ($exitCode -ne 0) {
        Write-Host ""
        Write-Host "ERROR: $errorMessage" -ForegroundColor Red
        Write-Host "Exit code: $exitCode" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit $exitCode
    }
}

# Установка политики выполнения (может потребоваться)
try {
    $currentPolicy = Get-ExecutionPolicy -Scope CurrentUser
} catch {
    Write-Host "WARNING: Cannot check execution policy" -ForegroundColor Yellow
}

Write-Host "======================================" -ForegroundColor Cyan
Write-Host "Audio Splitter Utility - Windows Launcher" -ForegroundColor Cyan
Write-Host "======================================" -ForegroundColor Cyan
Write-Host ""

# Проверка Python
Write-Host "[1/5] Checking Python installation..." -ForegroundColor Green
try {
    $pythonVersion = python --version 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Python not found"
    }
    Write-Host "  Found: $pythonVersion" -ForegroundColor Gray
} catch {
    Write-Host ""
    Write-Host "ERROR: Python not found!" -ForegroundColor Red
    Write-Host "Please install Python from https://www.python.org/downloads/" -ForegroundColor Yellow
    Write-Host "IMPORTANT: Check 'Add python.exe to PATH' during installation" -ForegroundColor Yellow
    Write-Host ""
    Read-Host "Press Enter to exit"
    exit 1
}

# Проверка FFmpeg
Write-Host "[2/5] Checking FFmpeg..." -ForegroundColor Green
try {
    $ffmpegExists = Get-Command ffmpeg -ErrorAction Stop
    Write-Host "  FFmpeg found" -ForegroundColor Gray
} catch {
    # Проверяем локальный ffmpeg.exe
    if (Test-Path ".\ffmpeg.exe") {
        Write-Host "  Using local ffmpeg.exe" -ForegroundColor Gray
        $env:Path = ".;" + $env:Path
    } else {
        Write-Host "  WARNING: FFmpeg not found" -ForegroundColor Yellow
        Write-Host "  Audio conversion may fail" -ForegroundColor Yellow
        Write-Host "  Download from: https://ffmpeg.org/download.html" -ForegroundColor Gray
    }
}

# Создание виртуальной среды
Write-Host "[3/5] Checking virtual environment..." -ForegroundColor Green
if (-Not (Test-Path ".\venv")) {
    Write-Host "  Creating virtual environment..." -ForegroundColor Gray
    python -m venv venv
    Test-CommandResult $LASTEXITCODE "Failed to create virtual environment"
    Write-Host "  Virtual environment created successfully" -ForegroundColor Gray
} else {
    Write-Host "  Virtual environment already exists" -ForegroundColor Gray
}

# Активация окружения
Write-Host "[4/5] Activating virtual environment..." -ForegroundColor Green
try {
    & ".\venv\Scripts\activate.ps1"
    Write-Host "  Environment activated" -ForegroundColor Gray
} catch {
    Write-Host "  Trying alternative activation..." -ForegroundColor Yellow
    try {
        & ".\venv\Scripts\activate.bat"
        Write-Host "  Environment activated via .bat" -ForegroundColor Gray
    } catch {
        Write-Host "  ERROR: Failed to activate environment" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
}

# Установка зависимостей
Write-Host "[5/5] Checking dependencies..." -ForegroundColor Green
if (-Not (Test-Path ".\venv\.installed")) {
    Write-Host "  Installing dependencies (this may take several minutes)..." -ForegroundColor Gray
    Write-Host "  Please wait..." -ForegroundColor Gray
    pip install -r requirements.txt
    Test-CommandResult $LASTEXITCODE "Failed to install dependencies`nPossible causes:`n  1. No internet connection`n  2. Firewall blocking access`n  3. Insufficient disk space"
    
    # Создаём маркер
    New-Item -Path ".\venv\.installed" -ItemType File -Force | Out-Null
    Write-Host "  Dependencies installed successfully" -ForegroundColor Green
} else {
    Write-Host "  Dependencies already installed" -ForegroundColor Gray
}

# Проверка моделей
if (-Not (Test-Path ".\pretrained_models\voxlingua107")) {
    Write-Host ""
    Write-Host "NOTE: Language identification model will be downloaded on first run" -ForegroundColor Yellow
    Write-Host "      This may take 5-10 minutes (~85 MB)" -ForegroundColor Yellow
}

# Запуск приложения
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Starting app.py..." -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

python app.py
$appExitCode = $LASTEXITCODE

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan

if ($appExitCode -ne 0) {
    Write-Host "Application exited with error code: $appExitCode" -ForegroundColor Red
    Write-Host ""
    Write-Host "Common issues:" -ForegroundColor Yellow
    Write-Host "  1. Model download failed - check internet connection" -ForegroundColor Gray
    Write-Host "  2. No audio files in the application directory" -ForegroundColor Gray
    Write-Host "  3. FFmpeg not installed - required for M4A conversion" -ForegroundColor Gray
    Write-Host ""
    Write-Host "Check log.txt for detailed error messages" -ForegroundColor Yellow
} else {
    Write-Host "Application completed successfully!" -ForegroundColor Green
}

Write-Host ""
Read-Host "Press Enter to exit"
exit $appExitCode
