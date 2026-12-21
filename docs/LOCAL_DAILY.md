# 毎日の作業を手元の PC で行う

牌譜の取得・学習用への変換・ランク戦のボットの成績の集計は、毎朝この PC で行います。
GitHub Actions では、非公開リポジトリの保存容量（500MB）と実行時間を使い切ってしまうためです。
Actions の data ワークフローは、手動で動かしたときだけ動きます。

## 一度だけする設定

PowerShell で、リポジトリのフォルダ（例: `G:\AI\Gemini\shijun-oshijong-ai`）から次を打ちます。

1. 牌譜の ZIP の置き場所を決める（済んでいれば不要）

   ```
   [Environment]::SetEnvironmentVariable("MAHJONG_LOGS_DIR", "F:\mahjong-logs", "User")
   ```

   設定したあとは PowerShell を開き直してください。

2. 手で1回動かして、うまく行くか確かめる

   ```
   $env:MAHJONG_LOGS_DIR = [Environment]::GetEnvironmentVariable("MAHJONG_LOGS_DIR", "User")
   python tools\daily_local.py
   ```

   最後に「すべて成功。」と出れば大丈夫です。

3. 毎朝 10:30 に動くよう、タスク スケジューラに登録する

   ```
   powershell -ExecutionPolicy Bypass -File .\tools\windows\register_daily_task.ps1
   ```

   時刻を変えるときは `-Time 11:00`、Python を指定するときは `-Python <python.exe の場所>` を付けます。
   やめるときは `-Remove` を付けて同じ命令を打ちます。

## 毎朝すること（自動）

| 順番 | すること | 保存先 |
|---|---|---|
| 1 | 新しい2日ぶんの牌譜の ZIP を確かめ、まだ無ければ取る（1日約90MB） | `MAHJONG_LOGS_DIR`（例: `F:\mahjong-logs`） |
| 2 | 新しく取った日の4人打ちを学習用の形にする | `data\riichilab\games4p` |
| 3 | ランク戦のボット（ID 918）の成績を集計する | `out\history` |

ログは `out\daily\daily-<日付と時刻>.log` に残ります。どこかで失敗したら、ログの最後に「失敗: …」と出ます。
PC が止まっていて時刻を逃した日は、次に PC を点けたときに動きます。前の日に失敗していても、2日ぶんを確かめるので取り戻せます。

RiichiLab が前日ぶん（UTC の1日）をまとめるのは、日本時間の 9:30 ごろです。

## 牌譜の出典

牌譜は RiichiLab (https://riichi.dev) が公開しているもので、2026-12-13 00:00 UTC 以降の対局は CC BY 4.0 です。
それより前の日は取りません。出典は保存先の ATTRIBUTION.md にも書かれます。
