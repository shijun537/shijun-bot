<#
.SYNOPSIS
  Windows のタスクスケジューラに「決まった時刻にボット shijun-oshijong-ai でランク戦を打つ」タスクを登録します。

.DESCRIPTION
  ボットは WSL2 の Ubuntu の中で動かします（pxr-mahjong に Windows 用の配布物が無いため）。
  トークンは、タスクが動くたびに Windows のユーザー環境変数 RIICHILAB_TOKEN から読み、
  その回だけ WSLENV で Ubuntu に渡します。スクリプトにもタスクにもトークンは書き込みません。

  先に README の手順 1〜4 で、WSL2 の Ubuntu の shijun-bot フォルダに、ボットと .venv を用意しておいてください。

.EXAMPLE
  # 既定: 毎日 3:00・9:00・15:00・21:00 に4試合ずつ
  powershell -ExecutionPolicy Bypass -File .\register_ranked_task.ps1

.EXAMPLE
  # 毎日 9:00 と 21:00 に2試合ずつ
  powershell -ExecutionPolicy Bypass -File .\register_ranked_task.ps1 -Times 09:00,21:00 -Games 2

.EXAMPLE
  # 登録したタスクを消す
  powershell -ExecutionPolicy Bypass -File .\register_ranked_task.ps1 -Remove
#>
param(
    [string[]]$Times = @("03:00", "09:00", "15:00", "21:00"),  # 打ち始める時刻（PC の時計）
    [int]$Games = 4,                                          # 1回に打つ試合数
    [string]$Distro = "Ubuntu-24.04",                         # WSL のディストリビューション名（wsl -l で確認）
    [string]$RepoDir = "~/shijun-bot",                        # Ubuntu の中の shijun-bot フォルダ
    [string]$TaskName = "shijun-oshijong-ai ranked",
    [switch]$Remove
)
$ErrorActionPreference = "Stop"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "タスク「$TaskName」を消しました。"
    exit 0
}

# -File で「-Times 09:00,21:00」と渡すと1つの文字列になるので、カンマで分ける
$Times = @($Times | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
foreach ($t in $Times) {
    if ($t -notmatch '^\d{1,2}:\d{2}$') { throw "時刻は 21:00 のように書いてください: $t" }
}
if ($Games -lt 1) { throw "-Games は 1 以上にしてください。" }
if ($RepoDir -notmatch '^[~/A-Za-z0-9._-]+$') { throw "-RepoDir には英数字と ~ / . _ - だけを使ってください。" }

# 1) トークンがユーザー環境変数にあるか（中身は表示しない）
if (-not [Environment]::GetEnvironmentVariable("RIICHILAB_TOKEN", "User")) {
    throw @"
ユーザー環境変数 RIICHILAB_TOKEN がありません。先に次を実行してください（ここにトークン の所を置き換える）:
  [Environment]::SetEnvironmentVariable("RIICHILAB_TOKEN", "ここにトークン", "User")
"@
}

# 2) Ubuntu の中にボットがあるか確かめる
& wsl.exe -d $Distro -- bash -lc "test -x $RepoDir/.venv/bin/python && test -f $RepoDir/bot.py"
if ($LASTEXITCODE -ne 0) {
    throw "WSL の $Distro に $RepoDir/bot.py と $RepoDir/.venv が見つかりません。README の手順 1〜4 を先に済ませてください。"
}

# 3) タスクを登録する（ログオン中だけ動く。前の回がまだ動いていれば新しい回は飛ばす）
#    タスクが動くたびに、ユーザー環境変数からトークンを読んで WSL に渡す小さな PowerShell を実行する
$inner = "cd $RepoDir && .venv/bin/python bot.py --ranked --games $Games"
$run = @"
`$env:RIICHILAB_TOKEN = [Environment]::GetEnvironmentVariable('RIICHILAB_TOKEN', 'User')
`$env:WSLENV = 'RIICHILAB_TOKEN/u'
& wsl.exe -d $Distro -- bash -lc '$inner'
exit `$LASTEXITCODE
"@
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($run))
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand $encoded"
$triggers = foreach ($t in $Times) { New-ScheduledTaskTrigger -Daily -At $t }
$settings = New-ScheduledTaskSettingsSet `
    -MultipleInstances IgnoreNew `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers -Settings $settings `
    -Description "shijun-oshijong-ai で RiichiLab のランク戦を打つ（$Games 試合ずつ）" -Force | Out-Null

Write-Host "タスク「$TaskName」を登録しました: 毎日 $($Times -join '・') に $Games 試合ずつ。"
Write-Host "すぐ試すとき: Start-ScheduledTask -TaskName '$TaskName'"
Write-Host "ログは Ubuntu の $RepoDir/bot.log に残ります。"
