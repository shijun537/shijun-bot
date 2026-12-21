# PC の手順: PR #19〜#21 の確かめと、Miai の打ち比べの分散の測定（E1〜E5、2026-12-21）

計画: 共有フォルダの holojan/loops.md の E1〜E5。ブランチ **holojan-local**（PR #21。#20・#19 の変更も入っている）。
場所: G:\AI\Gemini\shijun-oshijong-ai（PowerShell）。前提: docs/HOLOJAN_PC_TRIAL.md の手順 0〜3 が済んでいる（`.venv-holojan`、Rust と C++ ビルドツール、切り上げ満貫の riichienv）。
順番: PC の担当にいま入っている予定（HOLOJAN_PC_TRIAL.md）の**あと**。手順 7〜9 は CPU をたくさん使うので、ほかの重い実行と重ねない。

守ること:
- **マージしない。** 結果を報告して、マージは Shijun さんが決める（#21 → holojan-miai、#20 → holojan-training、#19 → main）。
- **この手順で打つのは合わせて約320半荘**（手順 8 で約80、手順 9 で 240）。**600半荘を超える実行はしない。**
- **手順 5 の CMake・mikiri のビルドと、手順 6 の重みの取得は、Shijun さんの了承のあとだけ。** 了承がまだなら手順 4 で止めて報告する。
- 止まったら「手順の番号・コミット（`git log --oneline -1`）・コマンド・最後の20行」を報告する。

`tools\count_players.py`（手本の打ち手の数え直し）と `tools\miai_speed.py`（Miai の速さ）を使います（12/21 に `tmp_count\` から移しました）。

## 1. ブランチを取る（1分）
```
cd G:\AI\Gemini\shijun-oshijong-ai
git fetch origin
git switch -c holojan-local origin/holojan-local
git log --oneline -1
.venv-holojan\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force runs | Out-Null
```
（すでに holojan-local があれば `git switch holojan-local` のあと `git pull`）

## 2. 試験（5〜10分、CPU）
```
python tests/test_players.py
python tests/test_run_queue.py
python tests/test_miai_player.py
python tests/test_duplicate.py
python tests/test_training.py
```
どれも最後に「すべて OK」。test_duplicate の「並べて打つ・分けて合わせる」の行の秒数も報告。

## 3. 手本の数え直し（5〜10分、CPU）
```
$arch = if ($env:MAHJONG_LOGS_DIR) { $env:MAHJONG_LOGS_DIR } else { "data\riichilab\archives" }
$zips = Get-ChildItem "$arch\*.zip" | Where-Object { $_.Name -ge '2026-12-14' -and $_.Name -lt '2026-12-21' } | ForEach-Object FullName
$zips.Count
python tools\count_players.py $zips --exclude-ids 553,833,885,900,906,842,245 --exclude-name "miai|distill|pxr" | Tee-Object runs\exclude_result.txt
```
`$zips.Count` は 7（12/14〜20）。7 でなければ止めて数を報告。
外す ID は 12/21 の PC の数え直しで Miai C（245）を足した。id 833 は今の名前が "Yuuaku" で名前では引っかからないので、ID で外している。pxr の別の版（pxr_7M_v0・pxr_7M_test など）は名前で外れる。
名簿（× のついていない行）に Miai 系・pxr・蒸留らしい名前が残っていたら、その ID を報告する（下の `$ex` に足す）。

## 4. 外した打ち手の手本の席が 0 か（本物の牌譜、5〜15分、CPU）
`--learn-from ucb` で手本を選び、1歩だけ学習して players.json を書かせます（学習の中身は見ません）。
```
$ex = "553,833,885,900,906,842,245"
python -m training.train --data data\riichilab\games4p --out runs\ucb-check --preset tiny --steps 1 --batch 8 `
    --eval-every 1 --eval-batches 1 --learn-from ucb --ucb-max 2.50 --min-games 200 --exclude-ids $ex --exclude-name "miai|distill|pxr"
python -c "import json; r = json.load(open('runs/ucb-check/players.json', encoding='utf-8')); print('手本の打ち手', r['selected_bots'], '体、手本の席 学習', r['train_seats'], '・確認', r['valid_seats'], '、対局の情報が無い牌譜', r['files_without_game_info']); print('外した打ち手の席（空なら良い）:', r['excluded_with_seats']); print('外した打ち手:', [(b['bot_id'], b['name'], b['train_seats'] + b['valid_seats']) for b in r['bots'] if b['excluded']]); print('手本にした打ち手:', [(b['bot_id'], b['name']) for b in r['bots'] if b['selected']])"
```
「外した打ち手の席」が `{}` であること（そうでなければ学習の時点で止まっている）。表示の4行を報告。
**了承がまだなら、ここで止めて 1〜4 の結果を報告する。**

## 5. Miai の推論エンジンを作る（10〜20分。Shijun さんの了承のあと）
CMake が無ければ入れる（`cmake --version` で版が出れば飛ばす）:
```
winget install --id Kitware.CMake -e
```
入れたときは PowerShell を開き直し、`cd G:\AI\Gemini\shijun-oshijong-ai`、`.venv-holojan\Scripts\Activate.ps1`、`$env:PYTHONUTF8 = "1"` をもう一度。
```
cd G:\AI\Gemini
git clone --depth 1 https://github.com/nanomena/mikiri
cd mikiri
cmake -S . -B build\native -DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON "-DCMAKE_C_FLAGS=/arch:AVX2 /D__FMA__" "-DCMAKE_CXX_FLAGS=/arch:AVX2 /D__FMA__"
cmake --build build\native --config Release
$dll = (Get-ChildItem build\native -Recurse -Filter "mikiri_c.dll" | Select-Object -First 1).FullName
$dll
$mj = Join-Path (Split-Path $dll) "mikiri.json"
Test-Path $mj
python -c "import json, sys; p = sys.argv[1]; d = json.load(open(p, encoding='utf-8')); d['4']['J'] = [1, 1, 1, 5]; json.dump(d, open(p, 'w', encoding='utf-8'), indent=2); print(d['4'])" $mj
```
.dll の場所、True、`'J': [1, 1, 1, 5]` の入った一覧が出ること。出なければビルドの最後の20行を報告。mikiri のコードは MIT。
**勧める:** `/arch:AVX2 /D__FMA__` を付けると、Miai の1回の推論が 184 ms から 33.6 ms になった（12/21 の PC で測定）。Miai は CPU だけで動くので、Miai を卓に入れる自己対戦と打ち比べでは、ここが速さを決める。AVX2 と FMA の無い CPU では動かないので、そのときはこの2つを外して作る。
`-DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON` は、Windows の .dll が関数を外に出すために要る（12/21 の PC で、無いと手順 7 で関数が見つからずに止まった）。すでにこれ無しでビルドしていたら、`build\native` を消してから作り直す。

## 6. Miai の重みを取る（数分。Shijun さんの了承のあと）
```
New-Item -ItemType Directory -Force G:\AI\Gemini\miai-weights | Out-Null
cd G:\AI\Gemini\miai-weights
gh release download v2612 --repo nanomena/mikiri --pattern "riichi-4p-2612.safetensors" --pattern "SHA256SUMS" --pattern "MODEL-LICENSE.txt"
$want = ((Select-String -Path SHA256SUMS -Pattern "riichi-4p-2612.safetensors").Line -split '\s+')[0]
$got = (Get-FileHash riichi-4p-2612.safetensors -Algorithm SHA256).Hash.ToLower()
if ($want -eq $got) { "一致" } else { "違う: $want / $got" }
```
gh が無いときは、ブラウザで https://github.com/nanomena/mikiri/releases の v2612 から同じ3つをこのフォルダに保存してから、下の3行。
「一致」が出ること。重みは Miai Model License 1.0（NOTICE.md）。リポジトリには入れない。

ここから先は同じ PowerShell で（`$dll` が入った状態）:
```
cd G:\AI\Gemini\shijun-oshijong-ai
$env:MIKIRI_LIB = $dll
$env:MIKIRI_BINDINGS = "G:\AI\Gemini\mikiri\bindings\python"
$env:MIKIRI_MODEL = "G:\AI\Gemini\miai-weights\riichi-4p-2612.safetensors"
```

## 7. Miai の速さ（5〜15分、CPU をたくさん使う）
```
$day = (Get-ChildItem data\riichilab\games4p -Directory | Sort-Object Name | Select-Object -Last 1).FullName
python tools\miai_speed.py --bindings $env:MIKIRI_BINDINGS --lib $env:MIKIRI_LIB --model $env:MIKIRI_MODEL --logs $day --games 5 --workers 1,6,10 | Tee-Object runs\miai_speed.txt
```
報告: runs\miai_speed.txt の全部。止まった席が 0 でなければ止める。

## 8. PR #20・#21 を本物の Miai で確かめる（約80半荘、CPU）
8a. 天鳳ルールの打ち比べが、変更の前（holojan-training）と後で同じこと:
```
git worktree add ..\sj-before origin/holojan-training
python -m training.duplicate --a rule --b rule:0.1 --seeds 5 --quiet --out runs\dup-after.json
cd ..\sj-before
python -m training.duplicate --a rule --b rule:0.1 --seeds 5 --quiet --out ..\shijun-oshijong-ai\runs\dup-before.json
cd ..\shijun-oshijong-ai
git worktree remove ..\sj-before
python -c "import json; a, b = (json.load(open(f'runs/dup-{x}.json', encoding='utf-8')) for x in ('before', 'after')); [d.pop('seconds') for d in (a, b)]; print('一致' if a == b else '違う')"
```
8b. 本物の Miai で、1本ずつ・並べる・分けて合わせるが同じ結果で、fallbacks と errors が 0（各24半荘）:
```
$m = @("--a", "miai:J", "--b", "miai:B", "--mode", "2v2", "--ruleset", "holojan", "--require-kiriage", "--quiet")
python -m training.duplicate @m --seed 5000 --seeds 4 --keep-games --out runs\miai-seq.json
python -m training.duplicate @m --seed 5000 --seeds 4 --jobs 4 --out runs\miai-par.json
python -m training.duplicate @m --seed 5000 --seeds 2 --keep-games --out runs\miai-p1.json
python -m training.duplicate @m --seed 5002 --seeds 2 --keep-games --jobs 2 --out runs\miai-p2.json
python -m training.duplicate --merge runs\miai-p1.json runs\miai-p2.json --out runs\miai-mrg.json
python -c "import json; L = lambda n: json.load(open(f'runs/miai-{n}.json', encoding='utf-8')); s, p, g = L('seq'), L('par'), L('mrg'); k = lambda d: json.dumps({x: v for x, v in d.items() if x not in ('seconds', 'units', 'merged_from')}, sort_keys=True); print('並べる', '一致' if k(s) == k(p) else '違う', '／合わせる', '一致' if k(s) == k(g) else '違う'); print('fallbacks', s.get('fallbacks'), p.get('fallbacks'), g.get('fallbacks')); print('errors', s.get('errors'), p.get('errors'), g.get('errors')); print('秒: 1本ずつ', s['seconds'], '・4プロセス', p['seconds'])"
```
「一致／一致」で、fallbacks と errors がすべて 0 であること。そうでなければ止めて報告（コードを直す）。
（Miai の打ち方に乱数が入っていると「違う」になる。そのときも止めて報告）

## 9. E5: 分散を測る（240半荘・40牌山、CPU をたくさん使う）
並べないときと並べたときの速さも、同じ実行の中で測ります。最初の10牌山は1本ずつ、残りの30牌山は `--jobs 10` で打ち、合わせて40牌山にします（1回で打ったのと同じ集計）。
```
$m = @("--a", "miai:J", "--b", "miai:B", "--mode", "2v2", "--ruleset", "holojan", "--require-kiriage", "--quiet")
python -m training.duplicate @m --seed 1000 --seeds 10 --keep-games --out runs\miai-var-seq.json
python -m training.duplicate @m --seed 1010 --seeds 30 --keep-games --jobs 10 --out runs\miai-var-par.json
python -m training.duplicate --merge runs\miai-var-seq.json runs\miai-var-par.json --keep-games --out runs\miai-var.json
python -c "import json, math; L = lambda n: json.load(open(f'runs/{n}.json', encoding='utf-8')); r, s, p = L('miai-var'), L('miai-var-seq'), L('miai-var-par'); print('1半荘の秒: 1本ずつ', round(s['seconds'] / 60, 2), '・10プロセス', round(p['seconds'] / 180, 2), '→', round((s['seconds'] / 60) / (p['seconds'] / 180), 1), '倍'); print('fallbacks', r.get('fallbacks'), 'errors', r.get('errors')); vp = r['points_diff']['var_per_game']['duplicate_luck']; vr = r['rank_diff']['var_per_game']['duplicate_luck']; print('順位点の差', round(r['points_diff']['duplicate_luck']['mean'], 2), '95%区間', [round(x, 2) for x in r['points_diff']['duplicate_luck']['ci95']]); print('points_diff の1半荘の分散（補正つき）', round(vp, 3), '・games_ratio', round(r['points_diff']['games_ratio']['duplicate_luck'], 3)); print('rank_diff の1半荘の分散（補正つき）', round(vr, 4), '・games_ratio', round(r['rank_diff']['games_ratio']['duplicate_luck'], 3)); n = lambda v, d: math.ceil(v * (2.8 / d) ** 2); [print(f'平均順位の差 {d}: {n(vr, d)} 半荘・{max(40, math.ceil(n(vr, d) / 6))} 牌山') for d in (0.05, 0.03)]; [print(f'順位点の差 {d}: {n(vp, d)} 半荘・{max(40, math.ceil(n(vp, d) / 6))} 牌山') for d in (1.0, 2.0, 3.0)]"
```
報告: 最後の表示の全部と、runs\miai-var.json（ファイルごと）。
「平均順位の差 0.05 / 0.03」は順位の単位、「順位点の差 1 / 2 / 3」はホロじゃんの順位点（ウマ 5-15、1000点を1）の単位です。
fallbacks か errors が 0 でなければ、その数も報告。

## このあと（12/21 21:35 の決定を反映）
- E6 の Miai B と J の打ち比べは回さない（手順 9 が兼ねた。3点を超える差は無かった）。代わりに、同じ局面で J と B が選ぶ手の一致率を数える（全体と、南3・南4局だけ。数分）。
- 自前の学習を続ける。卓の相手は天鳳ルールで育ったボット（Miai B・J、牌譜モデル）を多めにする（共有フォルダの holojan/opponent-pool-plan.md の S2・3.7・4.5）。
