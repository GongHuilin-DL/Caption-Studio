@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Caption Studio - Local Image-to-Prompt Workbench
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] python not found in PATH.
  echo         Install Python 3.9+ or activate your conda env first.
  pause
  exit /b 1
)

set PORT=8770
set EXTRA=
if /I "%~1"=="--mock" set EXTRA=--add-mock-model
if not "%~1"=="" if /I not "%~1"=="--mock" set EXTRA=--data-dir "%~1"

python app.py --port %PORT% %EXTRA%
if errorlevel 1 (
  echo.
  echo [HINT] Port busy? Try: python app.py --port 9000
  pause
)
endlocal
