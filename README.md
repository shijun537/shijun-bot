# shijun-oshijong-ai

自前の麻雀AI（4人打ちの立直麻雀）を育てるためのリポジトリです。
麻雀AIの対戦場 [RiichiLab](https://riichi.dev) のランク戦に出しているボット「shijun-oshijong-ai」（ボットID 918、2026-12-20 に shijun-bot から改名）も、ここから動かしています。

## いまの形（2026年12月21日）

| 部分 | いまの状態 |
|---|---|
| 自前のAI（本線） | RiichiLab の公開牌譜（2026-12-13 以降、CC BY 4.0）の手をまねる教師あり学習（`training/`）。最終順位と局の収支も一緒に予測させる学習（`--aux`）も選べます |
| 学習する場所 | 手元の Windows PC と GPU（RTX 4060 など）。GitHub Actions でも CPU で小さく試せます |
| 強さの測り方 | 簡単なルールのボット・ツモ切り・ひとつ前の自分・pxr-mahjong と打ち比べます。同じ牌山で席を回し、運の分を補正する打ち比べ（[docs/DUPLICATE.md](docs/DUPLICATE.md)）で、少ない半荘数でも差を見分けます。ランク戦の成績は、モデルの版ごとに分けて集計します |
| ランク戦のボット shijun-oshijong-ai | 判断はまだ pxr-mahjong（Shintaro Minami 氏、重みは CC BY-NC 4.0）に任せています。ルールは天鳳ルール（4人・東南戦・赤あり）です。自前のAIが育ったら切り替えます |
| 自己対戦 | 牌譜で学んだモデルを、自分どうしで打たせる強化学習（PPO）で鍛えます（`selfplay/`、[docs/SELFPLAY.md](docs/SELFPLAY.md)）。ルールは天鳳ルールか、ホロじゃんのランク戦ルール（切り上げ満貫あり）に近い設定を選べます（[docs/HOLOJAN.md](docs/HOLOJAN.md)）。ランク戦のボットは天鳳ルールのままです |
| 毎日の自動実行 | GitHub Actions が毎日 10:30（日本時間）に、ランク戦のボットの成績と前日ぶんの牌譜を作ります |
| ランク戦の実行 | 手元の Windows PC のタスクスケジューラで、決まった時刻に打ちます。GitHub Actions からは手動で打てます |

## 自前のAIを育てる

手順は [docs/TRAINING.md](docs/TRAINING.md) にまとめてあります。自前のAIの学習と評価には pxr-mahjong を使わないので、WSL2 なしで Windows のまま動きます。

```
python tools/download_archives.py --days 7                  # RiichiLab の牌譜（1日 約90MB、CC BY 4.0）
python tools/build_dataset.py --check 20                    # 4人打ちだけを学習に使える形にする
python -m training.train --data data/riichilab/games4p --out runs/v1 --preset gpu --device cuda
python -m training.evaluate --candidate runs/v1/best.pt --opponent rule --games 200
python tools/bot_history.py --bot-id 918 --versions docs/model_versions.csv   # ランク戦の成績
```

- 入力は RiichiEnv の盤面（bot.py がサーバーから受け取るものと同じ形）、出力は 82 通りの行動です。育ったモデルは、そのままボットに組み込めます。
- 手本にするのは、各局で最終順位が上位2人だった席の手です（RiichiLab には弱いボットも混ざるため）。
- 平均順位の差が標準誤差の2倍より小さいうちは、強くなったとは言えません。数百局が目安です。

## ランク戦のボット shijun-oshijong-ai

動かし方は [docs/BOT.md](docs/BOT.md) にあります。要点は次のとおりです。

- pxr-mahjong の判断で、RiichiLab の4人打ちランク戦（天鳳ルール）を打ちます。pxr-mahjong は WSL2 の Ubuntu で動かします。
- 返事は必ずサーバーが示した選択肢から選びます。pxr が失敗したり2秒以内に答えなかったりしたときはツモ切りで返すので、反則や時間切れになりません。
- 決まった時刻に打つときは、手元の Windows PC のタスクスケジューラに登録します（`tools/windows/register_ranked_task.ps1`）。
- 使うモデルを切り替えたら、[docs/model_versions.csv](docs/model_versions.csv) に1行足します。成績が版ごとに分かれて集計されます。

## GitHub Actions

| ワークフロー | いつ動くか | すること |
|---|---|---|
| data | 毎日 10:30（日本時間）と手動 | ランク戦のボットの成績（30日残す）と、前日ぶんの学習用の牌譜（1日だけ残す）を作ります。手動では、CPU での試し学習と pxr との打ち比べもできます |
| eval | 手動 | data の試し学習で作ったモデルを、ルールのボット・ツモ切り・pxr・旧版と打ち比べます |
| ranked | 手動 | ランク戦を打ちます。トークンはリポジトリの Secrets（`RIICHILAB_TOKEN`）からだけ読みます |
| test | プルリクエストと main への push | 道具と学習のテストと、模擬サーバーでボットに反則が出ないかを確かめます（トークン不要） |
| duplicate | 同じ牌山での打ち比べを変えたプルリクエストと main への push | 同じ牌山で席を回す打ち比べのテストをします |
| riichienv-kiriage | 切り上げ満貫の差分を変えたプルリクエストと手動 | 差分を当てた riichienv を Linux と Windows で作れるかを確かめます |

非公開リポジトリの無料の実行時間と保存容量（500MB）に収まるよう、ランク戦は自動では動かさず、牌譜は1日だけ残しています。

## フォルダの中身

- `training/`: 自前のAIのモデル・学習・打ち比べ（同じ牌山で席を回す打ち比べ、ホロじゃん設定も）
- `selfplay/`: 自己対戦（PPO）で鍛える仕組み
- `tileeff/`: 牌効率の計算（向聴数・受け入れ枚数・2手先の受け入れ）
- `tools/`: 牌譜の取得と変換、成績の集計、pxr の重みの取得、Windows のタスク登録、切り上げ満貫の riichienv を作る
- `patches/`: riichienv に当てる切り上げ満貫の差分（ホロじゃん用）
- `bot.py`・`pxr_agent.py`・`model_agent.py`: ランク戦のボット（`model_agent.py` は自前のモデルで打つ部分。[docs/MODEL_BOT.md](docs/MODEL_BOT.md)）
- `tests/`: テストと、ボットを試す模擬サーバー
- `docs/`: 学習の手順（TRAINING.md）、自己対戦（SELFPLAY.md）、同じ牌山での打ち比べ（DUPLICATE.md）、ボットの動かし方（BOT.md）、ホロじゃんルールでの自己対戦（HOLOJAN.md）とモデルの育て方（HOLOJAN_TRAINING.md）、使ったモデルの記録（model_versions.csv）

## データとライセンス

- **RiichiLab の牌譜:** 2026-12-13 以降の牌譜は CC BY 4.0 です。公開や再配布をするときは「RiichiLab (riichi.dev)」の名前、ライセンスへのリンク、変更点を書きます。それより前の牌譜は使いません。牌譜はこのリポジトリには入れません。
- **pxr-mahjong の重み:** CC BY-NC 4.0（非営利のみ・作者表示が必要）です。ランク戦のボットと打ち比べの相手としてだけ使い、お金の発生する使い方はしません。重みはこのリポジトリに入れず、配布元から各自で取得します。
- **自前のモデル:** pxr-mahjong の重みも、Mortal（AGPL-3.0）のコードも使っていません。公開するときは、学習に RiichiLab の牌譜を使ったことを書きます。
- 詳しくは [NOTICE.md](NOTICE.md) を見てください。
- 学習したモデルを公開するときのクレジットとライセンス表示の下書きは [NOTICE-MODEL.md](NOTICE-MODEL.md) にあります。
