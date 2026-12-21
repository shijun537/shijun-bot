# PC の手順: 手本の数え直し・Miai の準備・PR #20 の確かめ（2026-12-21）

PR #20（ブランチ holojan-miai）のための手順です。計画は docs/HOLOJAN_TRAINING.md の「Miai と打ち比べる」。
場所: G:\AI\Gemini\shijun-oshijong-ai（PowerShell）。前提: docs/HOLOJAN_PC_TRIAL.md の手順 0〜3 が済んでいる（`.venv-holojan`、Rust と C++ ビルドツール）。
順番: PC の担当にいま入っている予定の**あと**。手順 4 と 5 は CPU をたくさん使うので、ほかの重い実行と重ねない（重ねると速さが正しく出ない）。
**マージはしない。** 結果を報告して、マージは Shijun さんが決める（#20 → holojan-training、そのあと #19 → main）。
合わせて 40分〜1時間半の見込み（未測定）。

`tmp_count\` の2本（count_players.py・miai_speed.py）は計画づくり用の一時的な道具で、マージの前にこのブランチから消します。

## 1. ブランチを取る（1分）
```
cd G:\AI\Gemini\shijun-oshijong-ai
git fetch origin
git switch -c holojan-miai origin/holojan-miai
```
（すでに holojan-miai があれば `git switch holojan-miai` のあと `git pull`）
```
.venv-holojan\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force runs | Out-Null
```

## 2. 手本の数え直し（5〜10分、CPU）
Miai 系・pxr を手本から外したときの量と質を、前と同じ方法（前の4日で選び、後の3日で確かめる）で数えます。
```
$arch = if ($env:MAHJONG_LOGS_DIR) { $env:MAHJONG_LOGS_DIR } else { "data\riichilab\archives" }
$zips = Get-ChildItem "$arch\*.zip" | Where-Object { $_.Name -ge '2026-12-14' -and $_.Name -lt '2026-12-21' } | ForEach-Object FullName
$zips.Count
python tmp_count\count_players.py $zips --exclude-ids 553,833,885,900,906,842 --exclude-name "miai|distill|pxr" | Tee-Object runs\exclude_result.txt
```
`$zips.Count` は 7 のはず（12/14〜20）。7 でなければ、そこで止めて数を報告。
報告してほしいもの: runs\exclude_result.txt の全部。特に「上限が 2.50 以下…を除く」の行と、その下の名簿（× が外した打ち手、? は名前の分からない打ち手）。

## 3. Miai の推論エンジンを作る（10〜20分）
CMake が無ければ入れる（`cmake --version` で版が出れば飛ばす）:
```
winget install --id Kitware.CMake -e
```
入れたときは PowerShell を開き直し、`cd G:\AI\Gemini\shijun-oshijong-ai` と `.venv-holojan\Scripts\Activate.ps1` をもう一度。
```
cd G:\AI\Gemini
git clone --depth 1 https://github.com/nanomena/mikiri
cd mikiri
cmake -S . -B build\native
cmake --build build\native --config Release
$dll = (Get-ChildItem build\native -Recurse -Filter "mikiri_c.dll" | Select-Object -First 1).FullName
$dll
Test-Path (Join-Path (Split-Path $dll) "mikiri.json")
```
最後の2行で .dll の場所と True が出ること（mikiri.json が .dll と同じフォルダにある）。出なければ、ビルドの最後の20行を報告。
mikiri のコードは MIT。

ボット J（ホロじゃんのウマ 5-15 に合わせた順位の重み）を、.dll の隣の mikiri.json に足す:
```
$mj = Join-Path (Split-Path $dll) "mikiri.json"
python -c "import json, sys; p = sys.argv[1]; d = json.load(open(p, encoding='utf-8')); d['4']['J'] = [1, 1, 1, 5]; json.dump(d, open(p, 'w', encoding='utf-8'), indent=2); print(d['4'])" $mj
```
`'J': [1, 1, 1, 5]` が入った一覧が出ること。

## 4. Miai の重みを取る（数分）
```
New-Item -ItemType Directory -Force G:\AI\Gemini\miai-weights | Out-Null
cd G:\AI\Gemini\miai-weights
gh release download v2612 --repo nanomena/mikiri --pattern "riichi-4p-2612.safetensors" --pattern "SHA256SUMS" --pattern "MODEL-LICENSE.txt"
```
gh が無いときは、ブラウザで https://github.com/nanomena/mikiri/releases の v2612 から同じ3つを、このフォルダに保存する。
```
$want = ((Select-String -Path SHA256SUMS -Pattern "riichi-4p-2612.safetensors").Line -split '\s+')[0]
$got = (Get-FileHash riichi-4p-2612.safetensors -Algorithm SHA256).Hash.ToLower()
if ($want -eq $got) { "一致" } else { "違う: $want / $got" }
```
「一致」が出ること。重みは Miai Model License 1.0（NOTICE.md）。リポジトリには入れない。

## 5. 速さを測る（5〜15分、CPU をたくさん使う）
```
cd G:\AI\Gemini\shijun-oshijong-ai
$env:MIKIRI_LIB = $dll
$env:MIKIRI_BINDINGS = "G:\AI\Gemini\mikiri\bindings\python"
$env:MIKIRI_MODEL = "G:\AI\Gemini\miai-weights\riichi-4p-2612.safetensors"
$day = (Get-ChildItem data\riichilab\games4p -Directory | Sort-Object Name | Select-Object -Last 1).FullName
python tmp_count\miai_speed.py --bindings $env:MIKIRI_BINDINGS --lib $env:MIKIRI_LIB --model $env:MIKIRI_MODEL --logs $day --games 5 --workers 1,6,10 | Tee-Object runs\miai_speed.txt
```
報告してほしいもの: runs\miai_speed.txt の全部（同時 1・6・10 本の秒数、1回あたりの ms、止まった席）。

## 6. PR #20 を確かめる（10〜20分）
同じ PowerShell のまま（`$dll` と MIKIRI_* が入った状態）。
```
python tests/test_miai_player.py
python tests/test_duplicate.py
```
どちらも最後に「すべて OK」。

6a. 天鳳ルールの打ち比べが、変更の前と後で同じこと（CPU、数分×2）:
```
git worktree add ..\sj-before origin/holojan-training
python -m training.duplicate --a rule --b rule:0.1 --seeds 5 --quiet --out runs\dup-after.json
cd ..\sj-before
python -m training.duplicate --a rule --b rule:0.1 --seeds 5 --quiet --out ..\shijun-oshijong-ai\runs\dup-before.json
cd ..\shijun-oshijong-ai
git worktree remove ..\sj-before
python -c "import json; a, b = (json.load(open(f'runs/dup-{x}.json', encoding='utf-8')) for x in ('before', 'after')); [d.pop('seconds') for d in (a, b)]; print('一致' if a == b else '違う')"
```
「一致」が出ること。

6b. 本物の Miai で短く打つ（CPU、数分）:
```
python -m training.duplicate --a miai:J --b miai:B --mode 2v2 --seeds 2 --ruleset holojan --require-kiriage --out runs\miai-short.json
```
報告してほしいもの: 6 の2つの試験の最後の行、6a の「一致／違う」、6b の画面の全部（最後の JSON の fallbacks・errors・seconds を含む）。
fallbacks か errors が 0 でなければ、そこで止めて報告（コードを直す）。

## 7. このあと（6 が通り、Shijun さんの了承のあと）
Miai の B と J の打ち比べ 600半荘（docs/HOLOJAN_TRAINING.md の「Miai と打ち比べる」の最後のコマンド、`--seeds 100`）。
時間の目安: 600半荘 × 4席 × 1席1半荘の推論回数 ÷ 手順5の「全体で 回/秒」。
