# ホロじゃんのモデルを育てる

何切るアプリで使う、ホロじゃんのランク戦ルールのモデルを育てる手順です。
流れは「毎日の牌譜で牌譜モデルを作る → それを出発点に、ホロじゃんのルールで自己対戦（PPO）で鍛える」です。
RiichiLab のランク戦に出すボットは天鳳ルールのままで、この手順の影響を受けません。

ルールの合わせ方は docs/HOLOJAN.md、自己対戦の仕組みは docs/SELFPLAY.md にあります。

## 準備の状況

| もの | 状況 |
|---|---|
| ホロじゃんに近いルールの卓（`ruleset=holojan`） | 済み（#7） |
| 切り上げ満貫の riichienv（`tools/build_riichienv_kiriage.py`） | コードは済み。PC ではまだ作っていない（Rust と Visual Studio の C++ ビルドツールが要る） |
| 自己対戦の土台と、偏りを防ぐ仕組み（引き寄せ・相手を混ぜる・外の相手だけで評価・巻き戻し） | 済み（#14） |
| 順位点（ウマ・オカ）の報酬（`reward_mode=uma_oka`） | 済み（この変更）。**ウマと返し点の数値が未定** |
| 別の牌譜モデルを卓に混ぜる（`opponent_pool`） | 済み（この変更） |
| 毎日の牌譜の取得と変換（`tools/daily_local.py`） | 済み（#17）。12/13〜の牌譜が `data\riichilab\games4p` に入る |
| 出発点の牌譜モデル（`best.pt`） | まだ無い。下の手順2で作る |

## 決めること: ウマと返し点

`selfplay/configs/holojan_*.json` の `uma`（1位〜4位、1000点を1とする、合計0）と `return_points`（返し点）は空にしてあります。
入れないまま動かすと、理由を出して止まります。値が決まったら設定ファイルに書くか、`--set` で渡します。

```
--set "uma=[30, 10, -10, -30]" --set return_points=30000
```

- 順位点 = (最終持ち点 − 返し点) / 1000 + ウマ + (1位ならオカ)。オカ = (返し点 − 配給原点) × 4 / 1000。
- オカが無いルールなら `return_points` を配給原点と同じ 25000 にします（riichienv の対局は 25000 点で始まります）。
- 報酬は順位点 × `placement_scale`（初期値 0.02。順位点 50 で報酬 1）です。
- 学習中の評価で「良い・悪い」を決めるのは、今まで通り平均順位です。順位点は記録と画面の表示に足しました（`mean_points`）。

ランク戦のポイントがウマ・オカではなく「順位ごとの増減」だけなら、`reward_mode` を `rank` のままにして、
`rank_reward` にその増減を比で入れる方が合います（例: +60, +30, 0, −90 なら `[1.0, 0.5, 0, -1.5]`）。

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
    --steps 200000 --batch 1024 --workers 6 --eval-every 2000 --aux
```

- 1行目の確認で「再生できなかった局」が出ないことを先に見ます。切り上げ満貫の riichienv は天鳳ルールの点数も切り上げで計算するので、牌譜の点数と食い違う局が出るかもしれません。
  出た場合は、牌譜モデルだけ公式の riichienv 0.4.12 の環境（`pip install "riichienv==0.4.12"`）で作ります。
- フォルダ名の `1221` は、使った牌譜の最後の日です。あとで日ごとの版を並べるのに使います。

### 3. 小さく通す

```
python tests/test_selfplay.py
python -m selfplay.train --config selfplay/configs/holojan_tiny_cpu.json --init runs/hj-imit-1221/best.pt `
    --out runs/hj-try --set "uma=[...]" --set return_points=...
```

### 4. 本番

```
python -m selfplay.train --config selfplay/configs/holojan_rtx4060.json --init runs/hj-imit-1221/best.pt `
    --out runs/hj-sp1 --set "uma=[...]" --set return_points=...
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
