# 成績の確認と学習データの準備

GPU を使わずにできる、学習の前の段階の道具です。どれもトークン不要で、RiichiLab の公開データだけを読みます。
取ったデータは `data/` に入り、Git には入りません。

## 1. 成績を見る

```
python tools/bot_history.py --bot-id <ボットID>
python tools/bot_history.py --bot-id <ボットID> --logs 50
python tools/bot_history.py --bot-id <ボットID> --since 2026-12-20
```

- ボットID は RiichiLab の My Bots からボットのページを開いたときの URL の数字です。
- 順位の分布・平均順位・平均持ち点・レーティングの変化・切断とペナルティの回数を出します。
- `--logs 50` を付けると、直近50局の牌譜も取り、和了率・放銃率・立直率・副露率・平均の和了点と放銃点を出します。
- `--since` で、重みや設定を変えた日以降だけを見られます（変更の前後の比較に使います）。
- 切断やペナルティがあれば、その時刻の Actions の実行結果から `bot.log`（Artifacts、14日間）を見ます。

## 2. 牌譜を取る

```
python tools/download_archives.py --list
python tools/download_archives.py --days 1
```

- RiichiLab が日ごとに公開している ZIP を取り、大きさと SHA-256 を一覧と照らし合わせます。
- 1日ぶんは4人打ち約1.3万局、ZIP で約80〜90MB です（2026-12-13〜12-19 の7日ぶんで合計約590MB、2026-12-20 時点）。

## 3. 学習に使う形にする

```
python tools/build_dataset.py --check 20
python tools/build_dataset.py --export-steps 1000
```

- ZIP から4人打ちの完全な牌譜だけを取り出し、1局1ファイルの gzip JSONL（`data/riichilab/games4p/<日付>/<game_id>.json.gz`）にします。Mortal の学習コードが読む形と同じです。
- `--check` は、取り出した牌譜を RiichiEnv（天鳳ルール）で再生できるかを確かめ、判断の場面の数を出します。
- `--export-steps` は、判断の場面を `{"seat", "obs", "action"}` の形で書き出します。`obs` は bot.py がサーバーから受け取るものと同じ形なので、pxr-mahjong にそのまま渡せます。
- 場面を全部書き出すと1日ぶんで数十GBになります。学習では `tools/build_dataset.py` の `iter_decisions()` で牌譜から場面をその場で作ってください。
- ZIP の中の並び方は公式の説明が細かくないため、決め打ちしていません。最初の1日ぶんで、出てきた局数が一覧の `games_4p` と大きくずれていないか確かめてください。

## 使えるデータとライセンス

| データ | 場所 | 形 | 量 | 条件 |
|---|---|---|---|---|
| RiichiLab の牌譜（2026-12-13 以降） | 日ごとの ZIP、1局ごとの gz | MJAI JSONL | 1日 約1.3万局（4人打ち） | CC BY 4.0。研究・機械学習・再配布・商用も可。出典の表示が必要 |
| RiichiLab の牌譜（それより前） | ― | ― | ― | 個人の非商用の研究のみ、再配布不可。この道具では取りません |
| pjura/mahjong_board_states（Hugging Face） | 要サインイン・同意 | 打牌だけの特徴量（Parquet、511列） | 28GB・約6.5億行（天鳳 2009〜2019） | 表示は CC BY 4.0 だが、元は天鳳の牌譜。打牌の判断しか学べず、pxr の入力とも形が違う |
| 天鳳の鳳凰卓の牌譜 | 天鳳のサイト | 天鳳の形式（MJAI へ変換が必要） | 多い | 天鳳の牌譜の使用条件ははっきりしません。使うなら個人の研究にとどめ、配らないこと |

## 調べて見送ったもの

- **Mortal の学習コード**（AGPL-3.0）: 学習コードはありますが、このリポジトリに取り込むとリポジトリ全体が AGPL の条件を受けます。
  モデルの形が pxr と違うので、pxr の重みの続きを学ばせることもできません。使うなら別の場所に clone して、`data/riichilab/games4p/**/*.json.gz` を読ませます。
- **pxr-mahjong の学習コード**: 公開されていません（推論と対戦評価だけ）。続きを学ばせるなら、`iter_decisions()` と pxr のモデル定義（MIT）を土台に学習ループを書く必要があります。重みは CC BY-NC 4.0 のままです。
- **edgy-raven/nyckelfageln**（RiichiLab の牌譜を集めるコードあり）: ライセンスの表示が無いため、コードは使っていません。

## 4. GitHub Actions で毎日まとめて動かす（data.yml）

`.github/workflows/data.yml` が毎日 10:30（日本時間）に、shijun-bot（ボットID 918）の成績と、前日ぶんの学習用の牌譜を作ります。
結果は実行結果のページの「Summary」と「Artifacts」に出ます（成績は30日、牌譜は7日で消えます）。
Actions の画面から「data」→「Run workflow」で手動でも動かせ、`train_steps` に 1 以上を入れると、
その牌譜で CPU で小さく学習し、pxr と打ち比べた結果も Artifacts に残します。

## 5. 学習（training/）

牌譜の手をまねる教師あり学習の仕組みです。コードはこのリポジトリで書いたもの（MIT）です。

- 入力は RiichiEnv の `Observation.encode_extended()`（215 × 34）、出力は RiichiEnv の行動番号 82 通りです。bot.py がサーバーから受け取る盤面と同じ形なので、学習したモデルはそのままボットに組み込めます。
- 手本にする席は `--learn-from` で選べます。初期値の `top2` は、各局の最終順位が上位2人の手だけを使います（RiichiLab には弱いボットも混ざるため）。
- 確認用に、局単位で 2% を学習から外し、その正解率で `best.pt` を選びます。

CPU での動作確認（数秒）:

```
python tests/test_training.py
```

手元の牌譜での学習と評価:

```
python -m training.train --data data/riichilab/games4p --out runs/try --preset small --steps 2000
python -m training.evaluate --candidate runs/try/best.pt --opponent pxr --games 40
```

### GPU での学習の手順

1. NVIDIA の GPU がある Linux（WSL2 可）か、時間借りのクラウド GPU を用意する。
2. このリポジトリを clone し、Python 3.12 の venv で `pip install torch`（CUDA 版）と `pip install -r requirements.txt` を入れる。
3. 牌譜を取る: `python tools/download_archives.py --days 7` と `python tools/build_dataset.py --check 20`（7日ぶんで ZIP 約590MB）。
4. 学習する:

   ```
   python -m training.train --data data/riichilab/games4p --out runs/v1 --preset gpu --device cuda \
       --steps 200000 --batch 1024 --workers 8 --eval-every 2000
   ```

   `runs/v1/log.jsonl` の `valid_acc`（確認用データの正解率）が伸びなくなったら止めどきです。止めても `--init runs/v1/last.pt` で続きから学べます。
5. 打ち比べる: `python -m training.evaluate --candidate runs/v1/best.pt --opponent pxr --games 400 --device cuda`。
   平均順位が 2.50 より小さければ pxr より強い見込みです。差が標準誤差の2倍より小さいうちは、まだ分かりません。
6. 強ければ、別のボットとして RiichiLab に登録して、実戦で shijun-bot と比べます（bot.py への組み込みは別の作業）。

### pxr の重みから続きを学ばない理由

pxr-mahjong の学習用コードと学習用の入力の作り方は公開されていません。pxr のモデルは、局の最初からのイベントを順に読む独自の入力（Rust の部品で作る）を使うので、
牌譜からその入力と正解の手を作る部分を一から書き起こす必要があり、今回は見送りました。
自分のモデルは pxr の重みを使わないので、CC BY-NC 4.0 の非営利の条件は付きません（牌譜の CC BY 4.0 の出典表示は要ります）。

## 次の段階（GPU が要るところ）

- 学習: 上の「GPU での学習の手順」。自己対戦の強化学習は、教師あり学習で pxr に近づいてからの話です。
- 評価: `training/evaluate.py` のほか、pxr-mahjong に付いている `yamawake-arena` でも pxr 同士を打ち比べられます。
- 本番: 新しい重みは別のボットとして登録して、今の shijun-bot と成績を比べるのが安全です。
