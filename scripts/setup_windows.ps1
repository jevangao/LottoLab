# LottoLab v3.1 Windows 一键安装与定时推送注册脚本（在 PowerShell 中运行）
# 用法：powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1

$ErrorActionPreference = "Stop"
$RepoDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoDir

Write-Host "=== LottoLab Windows 一键配置 ===" -ForegroundColor Cyan
Write-Host "项目目录: $RepoDir"

# 1. 创建虚拟环境并安装依赖
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[1/4] 正在创建 Python 虚拟环境 (.venv)..." -ForegroundColor Yellow
    python -m venv .venv
} else {
    Write-Host "[1/4] 检测到已有 .venv，跳过创建。" -ForegroundColor Green
}

Write-Host "[2/4] 正在安装/更新依赖..." -ForegroundColor Yellow
& ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
& ".venv\Scripts\python.exe" -m pip install -r requirements.txt -q

# 2. 准备 .env 配置文件（飞书机器人 Webhook）
if (-not (Test-Path ".env")) {
    Write-Host "[3/4] 配置飞书自定义机器人 Webhook（直接回车可稍后手动编辑 .env）" -ForegroundColor Yellow
    $webhook = Read-Host "请输入 FEISHU_WEBHOOK_URL"
    $secret = Read-Host "请输入 FEISHU_SECRET（未开启签名校验直接回车）"
    @(
        "FEISHU_WEBHOOK_URL=$webhook"
        "FEISHU_SECRET=$secret"
    ) | Set-Content -Path ".env" -Encoding UTF8
    Write-Host "已写入 .env（已被 .gitignore 忽略，不会上传到 GitHub）。" -ForegroundColor Green
} else {
    Write-Host "[3/4] 检测到已有 .env，保留现有配置。" -ForegroundColor Green
}

# 3. 注册 Windows 任务计划程序：每天 18:00 自动出号、22:30 自动开奖对账
Write-Host "[4/4] 正在注册 Windows 定时任务..." -ForegroundColor Yellow
$RunBat = Join-Path $RepoDir "scripts\run_daily.bat"
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

$ActionPick = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$RunBat`" pick auto" -WorkingDirectory $RepoDir
$TriggerPick = New-ScheduledTaskTrigger -Daily -At 18:00
Register-ScheduledTask -TaskName "LottoLab_Pick" -Action $ActionPick -Trigger $TriggerPick -Settings $Settings -Description "LottoLab 每天 18:00 自动判断开奖日并推送飞书选号卡" -Force | Out-Null

$ActionSettle = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$RunBat`" settle auto" -WorkingDirectory $RepoDir
$TriggerSettle = New-ScheduledTaskTrigger -Daily -At 22:30
Register-ScheduledTask -TaskName "LottoLab_Settle" -Action $ActionSettle -Trigger $TriggerSettle -Settings $Settings -Description "LottoLab 每天 22:30 开奖后自动结算对账并推送飞书" -Force | Out-Null

Write-Host ""
Write-Host "=== 配置完成！===" -ForegroundColor Green
Write-Host "已注册两条定时任务（每次运行前自动 git pull 自升级，错过时间开机后自动补跑）："
Write-Host "  - LottoLab_Pick   : 每天 18:00（二/四/日双色球，一/三/六大乐透，周五自动跳过）"
Write-Host "  - LottoLab_Settle : 每天 22:30（开奖后自动对账并推送飞书）"
Write-Host ""
Write-Host "你可以立刻运行以下命令测试发一条飞书卡片：" -ForegroundColor Cyan
Write-Host "  .venv\Scripts\python.exe -m backend.daily_job --mode pick --lottery dlt --dry-run"
Write-Host "如需查看运行日志：type logs\daily.log"
