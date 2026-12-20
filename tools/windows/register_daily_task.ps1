<#
.SYNOPSIS
  Windows のタスクスケジューラに「毎朝、牌譜を取って学習用に変換し、成績を集計する」タスクを登録します。

.DESCRIPTION
  GitHub Actions の data ワークフローが毎日していた作業を、この PC で行います（GitHub の保存容量と実行時間を使わないため）。
  中身は tools/daily_local.py です。トークンは使いません。RiichiLab の公開データだけを読みます。
  牌譜の ZIP の置き場所は、ユーザー環境変数 MAHJONG_LOGS_DIR（例: F:\mahjong-logs）です。先に設定してください:
    [Environment]::SetEnvironmentVariable("MAHJONG_LOGS_DIR", "F:\mahjong-logs", "User")

.EXAMPLE
  # 既定: 毎日 10:30 に、このリポジトリの Python で動かす
  powershell -ExecutionPolicy Bypass -File .\tools\windows\register_daily_task.ps1

.EXAMPLE
  # 時刻と Python を指定する
  powershell -ExecutionPolicy Bypass -File .\tools\windows\register_daily_task.ps1 -Time 11:00 -Python C:\Python312\python.exe

.EXAMPLE
  # 登録したタスクを消す
  powershell -ExecutionPolicy Bypass -File .\tools\windows\register_daily_task.ps1 -Remove
#>
param(
    [string]$Time = "10:30",       # 動かす時刻（PC の時計。RiichiLab が前日ぶんをまとめるのは日本時間 9:30 ごろ）
    [string]$Python = "",          # 使う python.exe（省略するとリポジトリの .venv、無ければ PATH の python）
    [string]$TaskName = "shijun-oshijong-ai daily",
    [switch]$Remove
)
$ErrorActionPreference = "Stop"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "タスク「$TaskName」を消しました。"
    exit 0
}

if ($Time -notmatch '^\d{1,2}:\d{2}$') { throw "時刻は 10:30 のように書いてください: $Time" }
$RepoDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not (Test-Path (Join-Path $RepoDir "tools\daily_local.py"))) { throw "tools\daily_local.py が見つかりません: $RepoDir" }

# 1) 牌譜の置き場所
$logs = [Environment]::GetEnvironmentVariable("MAHJONG_LOGS_DIR", "User")
if (-not $logs) {
    throw @"
ユーザー環境変数 MAHJONG_LOGS_DIR がありません。先に次を実行してください（場所は自分の PC に合わせる）:
  [Environment]::SetEnvironmentVariable("MAHJONG_LOGS_DIR", "F:\mahjong-logs", "User")
"@
}

# 2) Python（リポジトリの .venv があればそれ）
if (-not $Python) {
    $venv = Join-Path $RepoDir ".venv\Scripts\python.exe"
    $Python = if (Test-Path $venv) { $venv } else { (Get-Command python -ErrorAction Stop).Source }
}
& $Python -c "import sys; assert sys.version_info >= (3, 10)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.10 以上が要ります: $Python" }

# 3) タスクを登録する（ログオン中だけ動く。前の回がまだ動いていれば新しい回は飛ばす。逃した回は PC を点けたときに動く）
$run = @"
`$env:MAHJONG_LOGS_DIR = [Environment]::GetEnvironmentVariable('MAHJONG_LOGS_DIR', 'User')
`$env:PYTHONUTF8 = '1'
Set-Location -LiteralPath '$RepoDir'
& '$Python' tools\daily_local.py
exit `$LASTEXITCODE
"@
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($run))
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand $encoded"
$trigger = New-ScheduledTaskTrigger -Daily -At $Time
$settings = New-ScheduledTaskSettingsSet `
    -MultipleInstances IgnoreNew `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "shijun-oshijong-ai: 牌譜の取得・学習用への変換・成績の集計（tools/daily_local.py）" -Force | Out-Null

Write-Host "タスク「$TaskName」を登録しました: 毎日 $Time に $RepoDir で tools\daily_local.py を動かします。"
Write-Host "牌譜の置き場所: $logs"
Write-Host "すぐ試すとき: Start-ScheduledTask -TaskName '$TaskName'"
Write-Host "ログは $RepoDir\out\daily\ に残ります。"
