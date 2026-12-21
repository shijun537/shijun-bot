# 12/21 夜の PC の予定（止まらずに次へ進む形）

PR #19〜#21 は main に入った（3498f98）。この予定は **ブランチ holojan-night**（main ＋ 一致率の道具・夜の関所・締め切りの時刻）で回す。
**12/22 朝 8:00 で終える**（Shijun さんの決定 12/21 22:14）。牌譜モデルは 4:00 で区切り、並べた実行は 8:00 を過ぎる区切りに入らない。
前半 A は PC のセッションがその場で判断しながら進め（約40分）、後半 B は `tools/run_queue.py` が上から順に回す（見ていなくてよい）。

この予定に入れないもの（そこで止めて報告）: 600半荘を超える打ち比べ、マージ、ファイルやフォルダを消すこと、
Miai を自己対戦の卓に入れる段（R2。コードがまだ無い）、合格の打ち比べ（自前の版ができてから）。

## A. その場で判断する段（約40分）

### A1. ブランチと試験（5分）
```
cd G:\AI\Gemini\shijun-oshijong-ai
.venv-holojan\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
git fetch origin
git switch -c holojan-night origin/holojan-night
git log --oneline -1
python tests/test_players.py
python tests/test_run_queue.py
python tests/test_training.py
```
3つとも「すべて OK」でなければ止めて報告（test_training は数分。「締め切りの時刻で止める（--until）: OK」の行が出ること）。

### A2. Miai を AVX2 付きで作る（10〜20分。古い build\native は消さずに残す）
```
cd G:\AI\Gemini\mikiri
cmake -S . -B build\native-avx2 -DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON "-DCMAKE_C_FLAGS=/arch:AVX2 /D__FMA__" "-DCMAKE_CXX_FLAGS=/arch:AVX2 /D__FMA__"
cmake --build build\native-avx2 --config Release
$dll = (Get-ChildItem build\native-avx2 -Recurse -Filter "mikiri_c.dll" | Select-Object -First 1).FullName
$mj = Join-Path (Split-Path $dll) "mikiri.json"
python -c "import json, sys; p = sys.argv[1]; d = json.load(open(p, encoding='utf-8')); d['4']['J'] = [1, 1, 1, 5]; json.dump(d, open(p, 'w', encoding='utf-8'), indent=2); print(d['4'])" $mj
cd G:\AI\Gemini\shijun-oshijong-ai
$env:MIKIRI_LIB = $dll
$env:MIKIRI_BINDINGS = "G:\AI\Gemini\mikiri\bindings\python"
$env:MIKIRI_MODEL = "G:\AI\Gemini\miai-weights\riichi-4p-2612.safetensors"
```
- すでに AVX2 付きの .dll があれば（12/21 に 33.6 ms を測ったもの）、作り直さずにその .dll を `$dll` にして J の行と環境変数だけ。
- **分かれ道:** ビルドが失敗したら、今まで使っていた `build\native` の .dll を `$dll` にして先へ進み、報告に「AVX2 なし」と書く（今夜の段は AVX2 が無くても回る。遅くなるのは 1v3 の打ち比べだけ）。

### A3. 速さ（5分）
```
$day = (Get-ChildItem data\riichilab\games4p -Directory | Sort-Object Name | Select-Object -Last 1).FullName
python tools\miai_speed.py --bindings $env:MIKIRI_BINDINGS --lib $env:MIKIRI_LIB --model $env:MIKIRI_MODEL --logs $day --games 3 --workers 1,10 | Tee-Object runs\miai_speed_avx2.txt
```
- 止まった席が 0 でなければ止めて報告（Miai を使う段に進めない）。
- **分かれ道:** 1回の推論（同時 1 の行の ms）が 50 ms 以下なら AVX2 が効いている。100 ms を超えたら報告に書く（今夜は進めてよい。R2 の割合を決めるときに使う）。

### A4. J と B の手の一致率（5〜10分、E6）
```
python tools\miai_agree.py --bindings $env:MIKIRI_BINDINGS --lib $env:MIKIRI_LIB --model $env:MIKIRI_MODEL --logs $day --games 5 --workers 10 | Tee-Object runs\miai_jb_agree.txt
```
- 「判定」の行をそのまま記録する。97%以上なら R2 で B と J を1つの相手として数え、未満なら別の相手として残す（opponent-pool-plan.md の 4.5）。今夜の段はどちらでも同じに進める。

### A5. 外す打ち手の名簿を、games4p にある日で作り直す（10〜15分）
```
$days = Get-ChildItem data\riichilab\games4p -Directory | ForEach-Object Name
$days -join ","
$arch = if ($env:MAHJONG_LOGS_DIR) { $env:MAHJONG_LOGS_DIR } else { "data\riichilab\archives" }
$zips = Get-ChildItem "$arch\*.zip" | Where-Object { $days -contains $_.BaseName.Substring(0, 10) } | ForEach-Object FullName
$zips.Count
python tools\count_players.py $zips --exclude-ids 553,833,885,900,906,842,245 --exclude-name "miai|distill|pxr" | Tee-Object runs\exclude_result_night.txt
python -m training.train --data data\riichilab\games4p --out runs\ucb-check-night --preset tiny --steps 1 --batch 8 `
    --learn-from ucb --ucb-max 2.50 --min-games 200 --exclude-ids 553,833,885,900,906,842,245 --exclude-name "miai|distill|pxr"
python -c "import json; r = json.load(open('runs/ucb-check-night/players.json', encoding='utf-8')); print('外した打ち手の席:', r['excluded_with_seats'] or 0)"
```
- `$zips.Count` が `$days` の数と同じであること。違えば止めて報告。
- **分かれ道:** 手本に残る打ち手の名前に、Miai・蒸留・pxr らしいもの（名前の規則で外れないもの）が残っていたら、その ID を `tools\windows\night_1221_queue.json` の `--exclude-ids` の後ろに足し、上の2行をもう1回だけ回す。2回目でも残るなら止めて報告。
- 「外した打ち手の席: 0」が出ること。出なければ止めて報告。

### A6. 後半を始める（同じ PowerShell で。環境変数が要る）
```
python tools\run_queue.py tools\windows\night_1221_queue.json 2>&1 | Tee-Object -Append runs\night_1221.log
```
始めたら、A2〜A5 の結果（A2 の分かれ道、A3 の ms、A4 の2行と判定、A5 の手本の打ち手の数と場面の数）を報告する。
PC を止めたいときは Ctrl+C。同じコマンドで、済んだ段を飛ばして続きから回る（牌譜モデルの途中だけは最初からになる）。
8:00 になると自分で止まる（終了コード 0、ログに「締め切り」）。

## B. 並べて回す段（見ていなくてよい。上から順に、失敗したらそこで止まる）

| 名前 | 中身 | 見込み | 関所（満たさなければ止まる） |
|---|---|---|---|
| e8-imit | 牌譜モデル本番（E8）。`--learn-from ucb` と外す ID・名前、最大200,000歩。**`--until 2026-12-22T04:00` で、4:00 を過ぎた次の確認（2,000歩ごと）で保存して終える** | 4:00 まで（約5時間。20,000歩の試しが30分〜1時間なら10万〜20万歩） | 外した打ち手に席があれば学習が止まる |
| e8-check | `night_check.py imit` | 数秒 | 外した打ち手 0 席、best.pt がある、正解率が最高から 0.01 以上落ちたまま3回続いていない |
| r1-s0 | 強化学習の基準 R1（自分 0.5・過去の自分 0.2・牌譜モデル 0.2・ルール 0.1）、種 0、200回、20回ずつ | 約2.2時間（20回 13分の実測から） | 20回ごとに進んでいなければ止まる |
| r1-s0-check | `night_check.py sp` | 数秒 | it_00200.pt と評価の行がある |
| var-1v3 | R1 の it_00200 対 Miai J、1v3、ホロじゃんのルール、60牌山（240半荘、種 30000 から） | 約15〜45分（AVX2 しだい）。見込みの最長1時間を足して 8:00 を過ぎるなら始めない | エラーで止まる |
| r1-s1 | R1 の種 1（E9 の「各案2本」の R1 側） | 8:00 まで（60〜80回の見込み。残りは次の夜に続きから） | 同上 |
| r1-s1-check | `night_check.py sp` | 数秒 | 同上 |

今夜は 8:00 まで（約9時間）。どの段も600半荘以下で、マージも消すこともしない。週の上限は案の40時間（`runs\pc_hours.json` に足していく。上限に達したら止まり、来週同じコマンドで続きから）。

## 朝 8:00 の見込み（23:00 に後半を始めたとき）
| 時刻 | 段 |
|---|---|
| 23:00〜4:00 | 牌譜モデル（4:00 の次の確認で終える） |
| 4:00〜6:10 | R1 種0（200回） |
| 6:10〜7:00 | Miai J との 1v3（240半荘） |
| 7:00〜8:00 | R1 種1（60〜80回まで。続きは次の夜） |
始めるのが遅れたら、牌譜モデルが短くなるのではなく（4:00 で区切るので）、後ろの段が短くなる。

## 朝に報告してほしいもの
```
python tools\run_queue.py tools\windows\night_1221_queue.json --status
Get-Content runs\night_1221.log -Tail 30
Get-Content runs\hj-imit-n1221\log.jsonl -Tail 2
python -c "import json; ev = [r for r in map(json.loads, open('runs/hj-sp-R1-s0/log.jsonl', encoding='utf-8')) if r.get('type') == 'eval']; [print(json.dumps(r, ensure_ascii=False)) for r in ev[-3:]]"
python -c "import json; d = json.load(open('runs/var-1v3-r1.json', encoding='utf-8')); p = d.get('points_diff', {}); print({k: p.get(k) for k in ('mean', 'ci95', 'var_per_game', 'games_needed')}); print('games_ratio', d.get('games_ratio'))"
```
- 止まっていたら: 止まった段の名前、`runs\night_1221.log` の最後の30行、関所の「止める:」の行。
- 済んだ段: 牌譜モデルの最高正解率と時間、R1 の最後の評価、1v3 の順位点の差と分散（R2 と合格の比べの半荘数をここから決める）。

## この先（今夜は回さない。12/21 22:06 の決定で Miai は学習の卓に入れない）
1. 次の夜: R1 種1 の続き → R2（牌譜モデル系を厚くした割合、Miai なし。opponent-pool-plan.md の S2）を種 0・1 で 200回ずつ → R1 と R2 の同じ回数の版どうしを 2v2 で比べる（E9）。
2. 各自己対戦のあとに、it_00200 を Miai J と 1v3・40牌山（種 40000〜40039）で試す（opponent-pool-plan.md の 3.8）。
3. `tmp_count\` は main から消した（6e0dbbe）。手順書の道具は `tools\` にある。
