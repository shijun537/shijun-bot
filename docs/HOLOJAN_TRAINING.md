# ホロじゃんのモデルを育てる

何切るアプリで使う、ホロじゃんのランク戦ルールのモデルを育てる手順です。
流れは「毎日の牌譜で牌譜モデルを作る → それを出発点に、ホロじゃんのルールで自己対戦（PPO）で鍛える」です。
RiichiLab のランク戦に出すボットは天鳳ルールのままで、この手順の影響を受けません。

ルールの合わせ方は docs/HOLOJAN.md、自己対戦の仕組みは docs/SELFPLAY.md、PC で小さく試す命令は docs/HOLOJAN_PC_TRIAL.md にあります。

## 準備の状況

| もの | 状況 |
|---|---|
| ホロじゃんに近いルールの卓（`ruleset=holojan`） | 済み（#7） |
| 切り上げ満貫の riichienv（`tools/build_riichienv_kiriage.py`） | コードは済み。PC ではまだ作っていない（Rust と Visual Studio の C++ ビルドツールが要る） |
| 自己対戦の土台と、偏りを防ぐ仕組み（引き寄せ・相手を混ぜる・外の相手だけで評価・巻き戻し） | 済み（#14） |
| 順位点（ウマ・オカ）の報酬（`reward_mode=uma_oka`） | 済み（この変更）。ウマ 5-15、25000点返し |
| 別の牌譜モデルを卓に混ぜる（`opponent_pool`） | 済み（この変更） |
| 毎日の牌譜の取得と変換（`tools/daily_local.py`） | 済み（#17）。12/13〜の牌譜が `data\riichilab\games4p` に入る |
| 出発点の牌譜モデル（`best.pt`） | まだ無い。下の手順2で作る |

## ウマと返し点

`selfplay/configs/holojan_*.json` には、ホロじゃんの四人麻雀ルールの値を入れてあります。
出典は holojan-guide リポジトリの `site/src/data/holojan-rules.csv`（`yonma-uma`・`yonma-genten`）です。

| 項目 | 値 |
|---|---|
| 順位ウマ | 5-15（1位 +15 / 2位 +5 / 3位 −5 / 4位 −15） |
| 配給原点・返し点 | 25000点・25000点返し（オカなし） |
| 1位必要点数 | 30000点（届かなければ延長戦。半荘戦は西場まで） |

- 順位点 = (最終持ち点 − 25000) / 1000 + ウマ。オカが無いので、1位に足す分はありません。
- 報酬は順位点 × `placement_scale`（初期値 0.02。順位点 50 で報酬 1）です。
- 学習中の評価で「良い・悪い」を決めるのは、今まで通り平均順位です。順位点は記録と画面の表示に足しました（`mean_points`）。
- ランクポイントの順位ごとの増減は、holojan-guide でも未確認のままです。ここでは使いません。
- riichienv の半荘で、1位必要点数に届かないときの延長（西入）がホロじゃんと同じ形かは、まだ確かめていません（docs/HOLOJAN.md の「まだ違うところ」）。

## 手順（Windows + RTX 4060）

### 1. ホロじゃん用の仮想環境（最初の1回）

docs/HOLOJAN.md の 1〜3 のとおり、Rust を入れ、`.venv-holojan` を作り、切り上げ満貫の riichienv を入れます。
`pip install torch` の代わりに CUDA 版の PyTorch を入れてください（docs/TRAINING.md の 3）。

牌譜モデルの学習も、自己対戦も、この `.venv-holojan` で行います。
盤面の特徴（`encode_extended`）は riichienv の版で変わることがあるので、学習した版と打つ版をそろえるためです（`.venv-train` は riichienv 0.4.8、こちらは 0.4.12+kiriage）。

### 2. 牌譜の再生を確かめ、牌譜モデルを作る

```
.venv-holojan\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
python tools/build_dataset.py --check 200
python -m training.train --data data/riichilab/games4p --out runs/hj-imit-1221 --preset gpu --device cuda `
    --steps 200000 --batch 1024 --workers 6 --eval-every 2000 --aux `
    --learn-from ucb --ucb-max 2.50 --min-games 200 --exclude-ids 553,833,885,900,906,842,245 --exclude-name "miai|distill|pxr"
```

- **手本は必ず `--learn-from ucb` と外す打ち手の指定で作ります**（ライセンスのため。NOTICE.md）。初期値の top2 のままだと、Miai と pxr の席も手本に入ります。
  始めると `runs/hj-imit-1221/players.json` に、打ち手ごとの手本の席の数が出ます。外した打ち手の席が 0 でなければ学習は止まります。
  同じとき `runs/hj-imit-1221/run-record.json` に、命令そのもの・コードの版（git のコミット）・読んだ日付のフォルダごとの局数と
  games.json の SHA-256 が残ります（始めるたびに1件ずつ足す。自己対戦も出発点の重みの SHA-256 とその重みが学んだ日付を残す）。
  2026-12-13 より前（CC BY 4.0 になる前）の日付のフォルダがあれば、学習は始まらずに止まります。公開のときはこのファイルで使った日付を示します。
  外す ID は使う日の範囲ごとに作り直します（共有フォルダの holojan のメモ、または `tools/count_players.py --exclude-name` で名簿を見る）。
- docs/HOLOJAN_PC_TRIAL.md の `runs/hj-imit-try`（top2 で作った試し）は、仕組みの確認だけに使い、どの学習の出発点にもしません。

- 1行目の確認で「再生できなかった局」が出ないことを先に見ます。切り上げ満貫の riichienv は天鳳ルールの点数も切り上げで計算するので、牌譜の点数と食い違う局が出るかもしれません。
  出た場合は、牌譜モデルだけ公式の riichienv 0.4.12 の環境（`pip install "riichienv==0.4.12"`）で作ります。
- フォルダ名の `1221` は、使った牌譜の最後の日です。あとで日ごとの版を並べるのに使います。

### 3. 小さく通す

```
python tests/test_selfplay.py
python -m selfplay.train --config selfplay/configs/holojan_tiny_cpu.json --init runs/hj-imit-1221/best.pt `
    --out runs/hj-try
```

### 4. 本番

```
python -m selfplay.train --config selfplay/configs/holojan_rtx4060.json --init runs/hj-imit-1221/best.pt `
    --out runs/hj-sp1
```

止めても `--resume` で続きから始まります。見方は docs/SELFPLAY.md の「様子を見る」と同じです。

## 毎日増える牌譜の混ぜ方

毎朝 `tools/daily_local.py` が新しい日の牌譜を `data\riichilab\games4p` に足します。これを2つの形で使います。

1. **出発点の牌譜モデルを作り直す（週に1回くらい）**
   前の牌譜モデルから続きを学びます。

   ```
   python -m training.train --data data/riichilab/games4p --out runs/hj-imit-1228 --init runs/hj-imit-1221/best.pt `
       --preset gpu --device cuda --steps 50000 --batch 1024 --workers 6 --eval-every 2000 --aux
   python -m training.evaluate --candidate runs/hj-imit-1228/best.pt --opponent runs/hj-imit-1221/best.pt --games 400
   ```

   新しい牌譜モデルで自己対戦をやり直すときは、新しい `--out` で始めます。動いている自己対戦の `--init` を途中で差し替えると、
   引き寄せる先と巻き戻しの基準が変わってしまうので、差し替えません。

2. **前の牌譜モデルを卓の相手に混ぜる（自己対戦の偏りを減らす）**
   日ごとに作った牌譜モデルは、少しずつ違う打ち方をします。これを `opponent_pool` に並べ、`opponent_mix` に `pool` を足すと、
   席ごとに1つが選ばれて座ります（学習はしません）。

   ```
   --set 'opponent_mix={"self": 0.45, "snapshot": 0.2, "imitation": 0.15, "pool": 0.1, "rule": 0.1}' `
   --set 'opponent_pool=["runs/hj-imit-1221/best.pt", "runs/hj-imit-1228/best.pt"]'
   ```

   評価の相手（`eval_opponents`）にも旧版の .pt を足せます。評価の相手を途中で変えると、前の評価と比べられなくなるので、新しい自己対戦を始めるときだけ変えます。

## Miai と打ち比べる（Miai をそのまま使えるかを見る）

Miai 麻雀（RiichiLab の上位）は、順位の重みを mikiri.json のボット設定で変えられます（重みそのものは天鳳ルールで学んだまま）。
同じ重みで、ボット B（そのまま）と J（ホロじゃんのウマ 5-15 に合わせた設定）をホロじゃんのルールで打ち比べ、
J が上ならアプリで Miai をそのまま使う道を考えます。ライセンスは NOTICE.md。

1. mikiri をビルドし、重み riichi-4p-2612.safetensors を取る（共有フォルダの holojan/pc-miai-steps.md の手順 2・3）。
2. mikiri.json（ビルドした mikiri_c の .dll と同じフォルダにあるもの）の `"4"` に、ボット J を1行足す:

   ```
   "J": [1, 1, 1, 5]
   ```

   mikiri の換算式（順位の境目ごとの重み × 4 × 12500 / 最後の数）で、1位 +15,000点・2位 +5,000点・3位 −5,000点・4位 −15,000点 になり、
   ホロじゃんのウマ 5-15 と同じです。ボット B は `[6, 6, 6, 1]`（1位 +450,000点相当。順位をとても重く見る）。
   J は Miai が学んだ設定の範囲の外かもしれません。それを確かめるのがこの打ち比べです。
3. 仕組みの確認（数分）と打ち比べ（600半荘）:

   ```
   $env:PYTHONUTF8 = "1"
   $env:MIKIRI_LIB = "G:\AI\Gemini\mikiri\build\native\Release\mikiri_c.dll"   # ビルドで出た .dll の場所
   $env:MIKIRI_BINDINGS = "G:\AI\Gemini\mikiri\bindings\python"
   $env:MIKIRI_MODEL = "G:\AI\Gemini\miai-weights\riichi-4p-2612.safetensors"
   python tests/test_miai_player.py
   python -m training.duplicate --a miai:J --b miai:B --mode 2v2 --seeds 2 --ruleset holojan
   python -m training.duplicate --a miai:J --b miai:B --mode 2v2 --seeds 100 --ruleset holojan --out runs/miai_j_vs_b.json
   ```

   - 2行目の短い実行で、出力の `fallbacks` と `errors` が 0 であることを先に見ます（Miai の手が合法手に見つからなかった数と、mikiri のエラーの数）。
   - 見るもの: 「平均順位点の差 A−B」の95%区間（ウマ 5-15・25000点返しの順位点。大きいほど J が強い）と平均順位の差。
   - 区間が0をまたがず J が上なら J、J が下なら B。またぐときは `--seeds 200` で1回だけ打ち直し、それでもまたぐなら B（学習した範囲の中の設定）。
   - 時間: 600半荘 × 4席の推論。holojan/pc-miai-steps.md の手順4で測った「全体で 回/秒」から見積もります（Miai は CPU で動きます）。

## PC で並べて速く回す（12 コア）

- **打ち比べを並べる:** `python -m training.duplicate ... --jobs 10`。牌山ごとに別のプロセスで打ちます。結果は1本ずつ打ったときと同じです（tests/test_duplicate.py で確かめています）。
  Miai は CPU で動くので、`--jobs` は CPU の数より少し少なく（12 コアなら 10）。GPU のモデル（.pt）どうしを並べると GPU を取り合うので、その場合は `--device cpu` にするか 2〜3 にします。
- **分けて打って合わせる:** 長い打ち比べは牌山の範囲を分け、`--keep-games --out part1.json` のように残してから、
  `python -m training.duplicate --merge part1.json part2.json --out all.json` で合わせます。1回で打ったときと同じ集計になります。
- **長い実行を順番に（1週間の上限つき）:** `python tools/run_queue.py runs/queue.json`。自己対戦は区切りごとに今週の時間を見て、上限で止まり、来週同じコマンドで続きから回ります。
  使い方は tools/run_queue.py の説明。上限（`weekly_hours`）は Shijun さんが決めます。

## 天鳳ルールの牌譜を使うときの注意

RiichiLab の牌譜は、ランク戦の天鳳ルールで打たれたボットどうしの対局です。

- **点数の違い:** 天鳳は切り上げ満貫なし（30符4翻のロンは子 7700点）、ダブロンなし（頭ハネ）です。牌譜モデルはその点数の前提で押し引きを覚えています。
  ホロじゃんとの差は、自己対戦で直していく部分です。牌譜モデルへの引き寄せ（`kl_coef`・`kl_target`）を強くしすぎると、天鳳の癖が残りやすくなります。
- **目標の違い:** 牌譜のボットは天鳳のランク戦の順位を目標に打っています。ホロじゃんのウマ・オカは、順位点の報酬で教え直します。
- **手本にする席:** `--learn-from top2`（初期値）は、天鳳ルールでの最終順位で上位2人を選びます。ホロじゃんの点数で数え直すと順位が入れ替わる対局もまれにありますが、そのままにしています。
- **再生のルール:** 牌譜は天鳳ルールで再生して盤面を作ります。手順2の再生の確認を、riichienv を入れ替えたときにも行ってください。
- **出典:** 2026-12-13 00:00 UTC 以降の牌譜は CC BY 4.0 です（docs/LOCAL_DAILY.md）。作ったモデルを配るときは出典を書きます。

## 変更の前と後を比べる

報酬を変えたので、同じ条件で前と後を打ち比べます。

1. **既定の設定が変わっていないこと:** `reward_mode=rank`（初期値）で、変更前の main と変更後を、同じ設定・同じ種で `tiny_cpu.json` を回し、`log.jsonl` の数値（`self_mean_rank_in_pool`・評価の `mean_rank`）が一致することを見ます。
2. **報酬の違い:** 同じ牌譜モデル・同じ設定・同じ種で、`reward_mode=rank` と `uma_oka` を同じ回数だけ回し、
   外の相手（`rule`・`imitation`）と同じ配牌で打たせた平均順位と平均順位点を比べます。短い実行では強さの差は誤差に埋もれます。
   差は ± の2倍を超えたときだけ違うとみなします。
