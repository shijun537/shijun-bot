# 七対子の癖を測る道具（計画 13. と chiitoitsu-decisions の 4.）

測るだけで、学習もモデルも変えません。計画は共有フォルダの
`holojan/human-like-plan-v2-20261224.md`（13. と 14.）と `holojan/chiitoitsu-decisions-20261224.md`（4.）、
走らせる前に決めた判定の線は `holojan/results.md` にあります。

| ファイル | 中身 | riichienv・torch |
|---|---|---|
| routes.py | 通常の手と七対子を分けた、打牌ごとの向聴数・受け入れ、2つの道の最善、七対子寄り（13.2）・七対子側（4.2） | 要らない |
| replay.py | MJAI の牌譜の再生（山の残り・河の順番つき） | 要らない |
| positions.py | 手本のボットの席の打牌の場面を集める | 要らない |
| sample.py | 測りの組を決まった乱数で選ぶ（lean: 4,000＋1,000、curve: 対子2〜6組 各1,000） | 要らない |
| inputs.py | (b′) の入力: 向聴数まわりのチャンネルを通常の手だけの値に入れ替える | numpy |
| check_shanten.py | 段1: 自分の向聴数の計算が `calculate_shanten` と一致するか（1万手） | riichienv |
| probe_channels.py | 段0: `encode_extended` のどのチャンネルが向聴数まわりの量かを、牌譜の場面で突き合わせる | riichienv・torch |
| score.py | 段2・3: モデルに打たせ、打牌の種類ごとの確率と argmax を書く | riichienv・torch |
| analyze.py | 段2・3 の集計と判定（半荘ごとのブートストラップ） | numpy |
| falsify.py | 段1.5: 七対子寄りと判定した50局面の画像と答えの用紙、答えの数え上げ | Pillow |
| bench.py | ベンチマーク A の七対子 v1 の候補を牌譜から拾い、問の画像と答えの用紙を作る | Pillow |
| render.py | 局面を画像にする（牌の絵は同じフォルダの `tiles/`、oshijong.com の牌、CC BY 4.0） | Pillow |

テスト（作り物の対局を使う。riichienv も torch も要りません）:

```
python tests/test_chiitoitsu.py
```

## PC での手順（Shijun さんの了承のあと）

どれも `runs\chiitoitsu\` に書くだけで、学習・重み・既存の結果には触りません。新しく入れるものはありません
（Pillow が無いときだけ、段1.5 とベンチマークの画像が作れません。そのときは止めて知らせてください）。

```
cd G:\AI\Gemini\mahjong\shijun-oshijong-ai
git fetch origin
git checkout chiitoitsu-measure
python tests/test_chiitoitsu.py
set E8=runs\<e8-imit の学習のフォルダ>
set IT=runs\hj-sp-R1-s0\checkpoints\it_01000.pt
```

`E8` のフォルダに `players.json`（手本に選んだ打ち手）と重みがあることを先に確かめます。

### 段0・段1（30分ほど）
```
python research/chiitoitsu/check_shanten.py --n 10000 > runs\chiitoitsu\check_shanten.txt
python research/chiitoitsu/positions.py --games-dir data\riichilab\games4p --since 2026-12-21 --players-json %E8%\players.json --out runs\chiitoitsu\positions.jsonl.gz --workers 8 > runs\chiitoitsu\positions.txt
python research/chiitoitsu/sample.py --positions runs\chiitoitsu\positions.jsonl.gz --out runs\chiitoitsu\sample.jsonl.gz > runs\chiitoitsu\sample.txt
python research/chiitoitsu/probe_channels.py --positions runs\chiitoitsu\positions.jsonl.gz --n 3000 --out runs\chiitoitsu\channel_map.json > runs\chiitoitsu\probe.txt
```
ここで止めて、4つの .txt を見せてください。`check_shanten.txt` で一致しない手が1つでもある、
または `probe.txt` で入れ替えるチャンネルが0個なら、段2 に進みません。

### 段1.5（Shijun さん 30分）
```
python research/chiitoitsu/falsify.py make --sample runs\chiitoitsu\sample.jsonl.gz --out runs\chiitoitsu\falsify
```
`falsify-1.png`〜`falsify-5.png` を見て、`answers.csv` に「打ってよい手」を記号で書きます（どれを七対子寄りと判定したかは見せていません）。
```
python research/chiitoitsu/falsify.py count --dir runs\chiitoitsu\falsify
```
3割以上が「人でも打つ」なら、段2 の結果を読む前に定義を直します。

### 段2・段3（数分〜数十分）
```
python research/chiitoitsu/score.py --sample runs\chiitoitsu\sample.jsonl.gz --model e8-imit=%E8%\<重みのファイル>.pt --model it_01000=%IT% --channel-map runs\chiitoitsu\channel_map.json --out runs\chiitoitsu\scores.jsonl.gz > runs\chiitoitsu\score.txt
python research/chiitoitsu/analyze.py --sample runs\chiitoitsu\sample.jsonl.gz --scores runs\chiitoitsu\scores.jsonl.gz --imit e8-imit --selfplay it_01000 --out runs\chiitoitsu\analysis.json > runs\chiitoitsu\analysis.txt
```

### ベンチマーク A の七対子 v1（候補を拾って用紙を作るだけ。数分）
```
python research/chiitoitsu/bench.py mine --games-dir data\riichilab\games4p --since 2026-12-21 --exclude runs\chiitoitsu\sample.jsonl.gz --out runs\chiitoitsu\bench-candidates.jsonl.gz --workers 8
python research/chiitoitsu/bench.py sheet --candidates runs\chiitoitsu\bench-candidates.jsonl.gz --out runs\chiitoitsu\bench-v1
```
`bench-v1\SHA256.txt` の値を results.md に書いて v1 を固定します。足りない型は、Shijun さんが手で作る問で補います。

### 手で作る問（Shijun さん）
牌譜で足りない型（R2 は特に少ない見込み）は、1行に1問の JSON に書いて画像と用紙にします。
書き方は `bench.py` の説明の「手で作る問」にあります。R2 は「黙聴の和了で着順が変わらず、立直なら上がりうるか」を
点数から計算して表示するので、本問・対の点差が合っているかをその場で確かめられます。
```
python research/chiitoitsu/bench.py custom --spec <問の書き出し.jsonl> --out runs\chiitoitsu\bench-v1-hand
```

## R2 の決まりの層（holojan/r2-guard-plan-20261225.md）
`guard.py` が決まりの層、`guard_check.py` が段2〜5 の集計、`guard_stage0.py` が段0（と段1 の riichienv の部分）。
判定の計算（`r2_candidates`）は自動の問（`autobench.py` の R2・R2c）と同じ関数を使う。どれも学習はしない。

```
git fetch origin
git checkout -B chiitoitsu-measure origin/chiitoitsu-measure
:: 段0（数分）: 点数の関数の名前、赤5の番号、立直の手の形、包んだプレイヤーで4半荘
python research/chiitoitsu/guard_stage0.py --games 4 --out runs\chiitoitsu\guard-stage0.json
:: 自動の問を拾い直す（赤5の数え方を直した版。十数分）
python research/chiitoitsu/autobench.py mine --games-dir data\riichilab\games4p --since 2026-12-21 --exclude runs\chiitoitsu\sample.jsonl.gz --out runs\chiitoitsu\autobench-v2.jsonl.gz --workers 8 > runs\chiitoitsu\autobench-v2-mine.txt
python research/chiitoitsu/autobench.py score --questions runs\chiitoitsu\autobench-v2.jsonl.gz --model e8-imit=runs\hj-imit-n1221\best.pt --model it_01000=runs\hj-sp-R1-s0\checkpoints\it_01000.pt --out runs\chiitoitsu\autobench-v2-scores.json > runs\chiitoitsu\autobench-v2-score.txt
:: 段2（十数分）: 牌譜の全部の判断に決まりを当てる
python research/chiitoitsu/guard_check.py logs --games-dir data\riichilab\games4p --since 2026-12-21 --out runs\chiitoitsu\guard-logs.json > runs\chiitoitsu\guard-logs.txt
:: 段3・4（数分）: 層が動いた数（測りの場面、自動の問の各型、条件を1つ外した場面）
python research/chiitoitsu/guard_check.py sets --sample runs\chiitoitsu\sample.jsonl.gz --questions runs\chiitoitsu\autobench-v2.jsonl.gz --out runs\chiitoitsu\guard-sets.json > runs\chiitoitsu\guard-sets.txt
```
段5（打ち比べ、1時間ほど）は段0〜4 の結果を見てから:
```
set R2_GUARD_LOG=runs\chiitoitsu\guard-dup.log
python -m training.duplicate --a guard:r2:runs\hj-sp-R1-s0\checkpoints\it_01000.pt --b runs\hj-sp-R1-s0\checkpoints\it_01000.pt --mode 2v2 --seeds 77 --ruleset holojan --out runs\chiitoitsu\guard-dup.json
python research/chiitoitsu/guard_check.py duplog --log runs\chiitoitsu\guard-dup.log
```
