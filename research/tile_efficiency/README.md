# 牌効率の一致率の調査

RiichiLab の牌譜で、実際の打牌がどれだけ牌効率（tileeff の計算）どおりだったかを数えます。
結果のまとめは [docs/TILE_EFFICIENCY.md](../../docs/TILE_EFFICIENCY.md) にあります。

## 動かす

GitHub Actions の「tile-efficiency」を手動で動かすのが簡単です（いちばん新しい1日ぶんの牌譜を取り、1000局を最長30分調べます）。
結果の表は実行ページの Summary とログに出ます。Artifacts の `tile-efficiency-<番号>` にも保存しますが、リポジトリの Artifacts の保存容量が一杯だと保存されません（2026-12-20 の実行がそうでした）。
残しておきたい結果は `results/<日付>/` に Markdown で置いています。

手元で動かすとき:

```
pip install numpy
python tools/download_archives.py --days 1
python -m research.tile_efficiency.analyze --zip data/riichilab/archives/2026-12-19.zip --games 300 --minutes 10
python -m research.tile_efficiency.report
```

外れの理由を調べるときは `analyze` に `--reasons` を付けます。牌効率とメタ（強さとの関係・立直が読まれているか）を調べるときは、
別の日の ZIP も取って次のようにします（2手先を計算しないので、多くの対局を調べられます）。

```
python -m research.tile_efficiency.analyze --zip <調べる日>.zip --rank-zip <別の日>.zip --no-depth2 --games 3000 --minutes 30
python -m research.tile_efficiency.meta
```

出力は `out/tile_efficiency/` に入ります（Git には入れません）。

| ファイル | 中身 |
|---|---|
| `bots.json` | その日のボットごとの対局数・平均順位と、「上位」にしたボット |
| `decisions.jsonl.gz` | 1行1場面。向聴数、受け入れ枚数、最大との差、他家の立直、現物かどうかなど |
| `results.json`, `results.md` | 一致率と95%信頼区間の表 |
| `run.json` | 何局・何場面を何秒で調べたか |
| `kyoku.jsonl.gz` | 局ごとの立直と和了（meta.py が使う） |
| `meta.json`, `meta.md` | 強さとの関係と、立直が読まれているかの表 |

## 数え方

- **場面**: ある席が牌を1枚切った瞬間。立直した後の打牌は選べないので数えません（宣言牌は数えます）。全員の手牌が牌譜に載っているので、4席とも数えます。
- **受け入れ最大**: 切った後の向聴数が一番小さく、その中で受け入れ枚数（見えている牌を引いた残り枚数）が一番多い牌。同点が複数あればどれを切っても一致です。
- **2手先**: 1向聴の場面は全部、2向聴は25%、3向聴以上は3%だけ、2手先の受け入れと良形率も計算します（時間がかかるため）。
- **強さ**: その日に100局以上打ったボットを平均順位で並べ、上から10体を「上位（top）」、残りを「その他（other）」にしています。
- **信頼区間**: 同じ対局の打牌は似ているので、対局ごとのまとまりを考えた95%区間です。
- **無作為の見込み**: 手牌の牌の種類から1つを無作為に選んだとき、受け入れ最大に当たる確率。比べる目安です。

kuikae（喰い替え）で切れない牌も選択肢に入れています。副露後の場面では一致率が少し低めに出ます。

## 出典

牌譜は RiichiLab (https://riichi.dev) が公開しているもので、2026-12-13 00:00 UTC 以降の対局は CC BY 4.0 です
（https://creativecommons.org/licenses/by/4.0/）。このフォルダの結果は、その牌譜から数を集計したもので、牌譜そのものは含みません。

## 毎回同じ物差しで測る

比べる数字は、同じ対局の集合・同じ抽出で数えます。次の3つを守ると、PC の速さやコアの数が違っても結果は同じになります。

- `--minutes 0`: 時間で止めず、`--games` 局を全部調べる（時間で止めると、PC の速さで調べる対局が変わります）
- `--seed`: 選ぶ対局を決める数。2手先の抽出も対局ごとにこの数から決まるので、同じ数なら同じ場面を数えます
- `--deviation-depth2`: 2手先は「立直のない場面で受け入れ最大を外した打牌」に全部使います。「2手先も最大」の割合は、
  外れかどうかに関係なく `--d2-sample`（既定 2%）の割合で無作為に選んだ場面だけで数えます

`--rank-from-rest` を付けると、ボットの平均順位を「調べなかった対局」だけでも数え、meta.py の運が入らない順位に使います（別の日の ZIP が要りません）。
同じ ZIP・同じ引数で、コアの数を 2 と 3 に変えても記録が1件も違わないことを確かめています。

```
python -m research.tile_efficiency.analyze --zip <7日分の ZIP を1つずつ> --games 3000 --minutes 0 --seed 20261221 --deviation-depth2 --rank-from-rest --min-games 300 --out out\tile_efficiency_v2
python -m research.tile_efficiency.report --out out\tile_efficiency_v2
python -m research.tile_efficiency.meta --out out\tile_efficiency_v2
```


## 押し引きと孤立した役牌を多くの対局で数える（軽い実行）

`--light` を付けると、2手先を計算せず、他家の立直がある場面と、手に孤立した字牌（1枚だけの字牌）がある場面だけを数えます。
返す場面の中身は付けないときと同じで、ほかの場面を飛ばすぶん速くなります。全体の一致率など、ほかの表はこの実行では出しません。

```
python -m research.tile_efficiency.analyze --zip <7日分の ZIP を1つずつ> --games 87424 --minutes 0 --seed 20261221 --light --rank-from-rest --min-games 300 --out out\tile_efficiency_light
python -m research.tile_efficiency.report --out out\tile_efficiency_light
python -m research.tile_efficiency.rules --out out\tile_efficiency_light
```

rules.py は、何切る練習アプリ向けに、上位ボットの押し引きと孤立した役牌の扱いを短い決まりにまとめ（rules.md）、
決まりを対局の半分で作って残りの半分で当たる割合を確かめ、決まりに合う上位ボットの打牌から何切る問題を10問選びます。
全部の場面を数えた実行（`--light` なし）なら、上位ボットの外れのうち2つの決まりで説明できる割合も出します。

押し引きの決まりは「立直者に親がいるか」と「巡目」でも分け直し、例外を足すと確かめる側で当たる割合が上がるかを
rules.md の最後の節に出します（対局ごとの差の 95% 区間の下限が 0 より上なら採る）。
分け方は Mizukami & Tsuruoka「Building a computer Mahjong player based on Monte Carlo simulation and opponent models」
（IEEE CIG 2015, pp.275–283, DOI 10.1109/CIG.2015.7317929）の相手モデル（テンパイ・当たり牌・打点）を参考にしています。
この節には analyze.py の記録に `riichi_dealer` が要ります（この変更より前の decisions.jsonl.gz では節を出しません）。

## ラス回避の表

report.py は、局の始めの順位とラスとの点差ごとに、立直のない場面で外れのうち打点に寄せた割合と、押し引きの場面で降りた割合を出します。
RiichiLab のレーティングは対局の順位の並びだけで決まり、天鳳の段位のようにラスだけを重く罰する仕組みは公開資料（https://riichi.dev/docs/rating）に書かれていません。

## 分けて回す（GitHub Actions）

1,916局のように多い対局は、`analyze.py --shard i/n` で n 本に分けて回し、`merge_shards.py` でまとめます。
どの対局を選ぶか（`--games`・`--seed` と ZIP で決まる）とボットの順位（`--rank-from-rest` を含む）は分けないときと同じで、
まとめた記録と集計は分けないときと一致します（`tests/test_tile_efficiency_study.py` で確認）。

```
python -m research.tile_efficiency.analyze --zip <日>.zip ... --games 1916 --seed 20261221 --shard 0/16 --out out/shard0
（i = 0〜15 で同じように）
python -m research.tile_efficiency.merge_shards --out out/tile_efficiency out/shard0 out/shard1 ...
python -m research.tile_efficiency.report
```

`.github/workflows/tile-efficiency-cloud.yml` はこれを Actions で並列に回します。ブランチ `tile-eff-cloud-run` に push すると動き、
何を調べるかはそのファイルの `env`（日付・対局数・種・引数・まとめた後に動かすもの・ジョブ数）で決めます。
公開リポジトリの前提です（1ジョブ4コア）。結果は実行ページの Summary と、Artifacts の `tile-eff-merged` に出ます。
