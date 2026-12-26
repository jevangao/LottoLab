@echo off
chcp 65001 >nul
setlocal

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_DIR=%%~fI"
cd /d "%REPO_DIR%"

if not exist "logs" mkdir "logs"
set "MODE=%~1"
if "%MODE%"=="" set "MODE=pick"
set "LOTTERY=%~2"
if "%LOTTERY%"=="" set "LOTTERY=auto"

echo [%date% %time%] Start daily_job mode=%MODE% lottery=%LOTTERY% >> "logs\daily.log"
".venv\Scripts\python.exe" -m backend.daily_job --mode %MODE% --lottery %LOTTERY% >> "logs\daily.log" 2>&1
set "EXIT_CODE=%ERRORLEVEL%"
echo [%date% %time%] Done exit_code=%EXIT_CODE% >> "logs\daily.log"
exit /b %EXIT_CODE%
