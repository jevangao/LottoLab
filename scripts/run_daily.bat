@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_DIR=%%~fI"
cd /d "%REPO_DIR%"

if not exist "logs" mkdir "logs"
set "MODE=%~1"
if "%MODE%"=="" set "MODE=pick"
set "LOTTERY=%~2"
if "%LOTTERY%"=="" set "LOTTERY=auto"

echo [%date% %time%] Start daily_job mode=%MODE% lottery=%LOTTERY% >> "logs\daily.log"

REM === 自动检查并拉取 GitHub main 最新代码 ===
set "OLD_HEAD="
set "NEW_HEAD="
for /f "delims=" %%H in ('git rev-parse --short HEAD 2^>nul') do set "OLD_HEAD=%%H"
git pull --ff-only origin main >> "logs\daily.log" 2>&1
if errorlevel 1 (
    echo [%date% %time%] [WARN] git pull 失败，继续使用当前版本 %OLD_HEAD% 运行 >> "logs\daily.log"
) else (
    for /f "delims=" %%H in ('git rev-parse --short HEAD 2^>nul') do set "NEW_HEAD=%%H"
    if not "!OLD_HEAD!"=="!NEW_HEAD!" (
        echo [%date% %time%] [AUTO-UPDATE] 代码已自动升级: !OLD_HEAD! -^> !NEW_HEAD! >> "logs\daily.log"
        git diff --name-only !OLD_HEAD! !NEW_HEAD! | findstr /i "requirements.txt" >nul
        if not errorlevel 1 (
            echo [%date% %time%] [AUTO-UPDATE] 检测到 requirements.txt 变更，自动更新依赖... >> "logs\daily.log"
            ".venv\Scripts\python.exe" -m pip install -r requirements.txt -q >> "logs\daily.log" 2>&1
        )
    )
)

".venv\Scripts\python.exe" -m backend.daily_job --mode %MODE% --lottery %LOTTERY% >> "logs\daily.log" 2>&1
set "EXIT_CODE=%ERRORLEVEL%"
echo [%date% %time%] Done exit_code=%EXIT_CODE% >> "logs\daily.log"
exit /b %EXIT_CODE%
