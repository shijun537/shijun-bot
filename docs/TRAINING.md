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
- 毎朝の取得・変換・成績の集計は、手元の PC で自動で行えます（[LOCAL_DAILY.md](LOCAL_DAILY.md)）。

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

`.github/workflows/data.yml` が毎日 10:30（日本時間）に、ランク戦のボット shijun-oshijong-ai（ボットID 918）の成績と、前日ぶんの学習用の牌譜を作ります。
結果は実行結果のページの「Summary」と「Artifacts」に出ます（成績は30日、牌譜は1日で消えます）。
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

### Windows で GPU を使って学習する（RTX 4060 など）

自前モデルの学習と評価は pxr-mahjong を使わないので、WSL2 なしで Windows のまま動きます。
riichienv には Windows 用の配布物（wheel）があり、GitHub Actions の Windows でも試験を通しています（GPU は試せていません）。

#### フォルダの置き場所（SSD と HDD を分ける）

例として、リポジトリを G ドライブ（SSD）、取ってきた牌譜の ZIP を F ドライブ（HDD）に置きます。

| 置くもの | 場所 | 理由 |
|---|---|---|
| リポジトリ（コード） | `G:\AI\Gemini\shijun-oshijong-ai` | |
| 牌譜の ZIP（取ってきたまま） | `F:\mahjong-logs` | 大きいが、読むのは変換するときだけなので HDD でよい |
| 学習用に変換した牌譜 | リポジトリの中の `data\riichilab\games4p` | 学習中に何度も読むので SSD に置く |
| 学習したモデル | リポジトリの中の `runs\` | 同上 |
| 学習したモデルの控え | `F:\mahjong-models` | SSD が壊れたときのため |

`data\` と `runs\` は Git の対象外なので、コミットやプルリクエストには入りません。

最初の1回だけ、PowerShell で次を実行します。サインインの画面が出たら GitHub にサインインします（`git` が見つからないと出たら、https://git-scm.com から Git for Windows を入れます）。すでに同じ場所に取ってあれば、1行目は要りません。

```
git clone https://github.com/shijun537/shijun-oshijong-ai.git G:\AI\Gemini\shijun-oshijong-ai
[Environment]::SetEnvironmentVariable("MAHJONG_LOGS_DIR", "F:\mahjong-logs", "User")
```

2行目で、牌譜の ZIP の置き場所を `F:\mahjong-logs` に決めます。設定したあとは PowerShell を開き直してください。
`tools/download_archives.py` はそこに ZIP を保存し、`tools/build_dataset.py` はそこから ZIP を読みます。
その場だけ別の場所を使うときは、`--out`（download_archives.py）や `--archives`（build_dataset.py）で指定できます。

1. Python 3.12 を python.org から入れる（インストーラーで「Add python.exe to PATH」に印を付ける）。
2. PowerShell で、このリポジトリのフォルダ（`cd G:\AI\Gemini\shijun-oshijong-ai`）に移って仮想環境を作る:

   ```
   py -3.12 -m venv .venv-train
   .venv-train\Scripts\Activate.ps1
   ```

   「スクリプトの実行が無効」と出たら、`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` を一度実行します。
3. GPU 用の PyTorch を入れる。[pytorch.org の Get Started](https://pytorch.org/get-started/locally/) で Windows・Pip・Python・CUDA を選ぶと出るコマンドを使います（`pip install torch` だけだと、Windows では CPU 版が入ります）。
4. 残りを入れて、GPU が見えるか確かめる:

   ```
   pip install -r requirements-train.txt
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   $env:PYTHONUTF8 = "1"
   python tests/test_training.py
   ```

   `True` と GPU の名前が出て、最後に「すべて OK」と出れば準備完了です。
5. 牌譜を取る（7日ぶんで ZIP 約590MB、変換後もほぼ同じ大きさ）:

   ```
   python tools/download_archives.py --days 7
   python tools/build_dataset.py --check 20
   ```

   ZIP は `F:\mahjong-logs` に、変換した牌譜はリポジトリの中の `data\riichilab\games4p` に入ります。

6. 学習する。RTX 4060（8GB）なら gpu の大きさ・バッチ 1024 で収まる見込みです。メモリ不足と出たら `--batch 512` にします:

   ```
   python -m training.train --data data/riichilab/games4p --out runs/v1 --preset gpu --device cuda `
       --steps 200000 --batch 1024 --workers 6 --eval-every 2000
   ```

   - 速さを決めるのは、牌譜から盤面を作る CPU の側です。`--workers` は CPU のコア数より少し少なめにします。
   - `runs/v1/log.jsonl` の `valid_acc`（確認用データの正解率）が伸びなくなったら止めどきです。Ctrl+C で止めても、`--init runs/v1/last.pt` で続きから学べます。
7. 強さを測る（次の節）。
8. 学習したモデルを F ドライブにも控えておく。`git pull` で新しいコードを取る前にも、そのたびに実行しておくと安心です:

   ```
   robocopy runs F:\mahjong-models\runs /E /XO
   ```

   `runs\` の中身を `F:\mahjong-models\runs` にコピーします。新しくなったファイルだけを写し、F 側のファイルは消しません。

WSL2 の Ubuntu でも同じ手順で動きます（仮想環境は `python3 -m venv`、有効にするのは `source .venv-train/bin/activate`）。

### pxr を使わずに伸びを測る

| 物差し | コマンドの例 | 見方 |
| --- | --- | --- |
| 簡単なルールのボット | `python -m training.evaluate --candidate runs/v1/best.pt --opponent rule --games 200` | まず平均順位 2.5 より小さくなること |
| ひとつ前の自分 | `python -m training.evaluate --candidate runs/v2/best.pt --opponent runs/v1/best.pt --games 400` | 2.5 より小さければ新しい版が強い |
| ランク戦の成績 | `python tools/bot_history.py --bot-id 918 --versions docs/model_versions.csv` | 版ごとの平均順位と4位率 |

- GitHub Actions の「eval」ワークフローでも打ち比べられます。data ワークフローの試し学習が残したモデルを実行ID で指定し、相手に rule・tsumogiri・pxr・別の実行ID（旧版）を選びます。
- `--opponent tsumogiri` は、ツモ切りだけをする一番弱い基準です。
- 平均順位の差が標準誤差（± の数字）の2倍より小さいうちは、強くなったとは言えません。数百局が目安です。
- ランク戦で使うモデルを切り替えたら、`docs/model_versions.csv` に切り替えた時刻と名前を1行足します。毎日の data ワークフローが版ごとに分けて集計します。
- pxr を物差しにしたいときは、今まで通り `--opponent pxr` も使えます（pxr-mahjong が入った環境で）。

### 順位と収支も一緒に予測させる（--aux）

`--aux` を付けると、打つ手に加えて「その席の最終順位（1〜4位）」と「その局の収支（点）」も一緒に予測させます。
囲碁の KataGo が「最後の陣地と点差」を一緒に予測させて学習を速めたのと同じ考え方で、予測そのものは打ち方には使いません。
後で自己対戦の強化学習をするときの「局面の見込み」の土台にもなります。

```
python -m training.train --data data/riichilab/games4p --out runs/v2aux --preset gpu --device cuda `
    --steps 200000 --batch 1024 --workers 6 --eval-every 2000 --aux
```

- 損失の重みは `--aux-rank-weight`（初期値 0.5）と `--aux-delta-weight`（初期値 0.5、収支は1万点を1として測る）で変えられます。まだ調整していない値です。
- `log.jsonl` に `valid_rank_acc`（順位の正解率）と `valid_delta_mae`（収支の平均誤差、点）が増えます。`train_loss` と `valid_loss` は手の損失だけなので、`--aux` の有無で比べられます。
- `--init` に `--aux` なしで学んだチェックポイントを渡すと、予測の頭を足してから続きを学びます。
- `--aux-loss hlgauss` を付けると、収支を1つの値として当てる（回帰）代わりに、2,500点きざみの目盛りごとの確率として当てます（HL-Gauss。"Stop Regressing", ICML 2024）。
  目盛りは ±30万点まであり、1局で動く点はこの範囲に収まるので、答えを丸めたり切り捨てたりはしません。予測値は確率で重みを付けた平均です。
  回帰で学んだチェックポイントを `--aux-loss hlgauss` で続けることはできません（逆も同じ）。
- 足す前と後を比べるときは、`--aux` 以外（牌譜・`--steps`・`--seed`）をそろえ、同じ配牌（`training.evaluate` の `--seed`）で打たせます。

GitHub Actions では、data ワークフローを手動で動かすときに `compare_aux` に印を付けると、同じ牌譜・歩数・シードで足す前と後を学習し、
ルールの相手・旧版のモデル（`reference_run` に data の実行ID）・お互いと打たせ、Summary に表を出します（`tools/compare_report.py`）。
`compare_variants` で比べる版を2つか3つ選べます（`base,aux` が初期値。`base,aux,aux-hlgauss` なら、予測なしと回帰、回帰と HL-Gauss を隣どうしで比べます）。

### pxr の重みから続きを学ばない理由

pxr-mahjong の学習用コードと学習用の入力の作り方は公開されていません。pxr のモデルは、局の最初からのイベントを順に読む独自の入力（Rust の部品で作る）を使うので、
牌譜からその入力と正解の手を作る部分を一から書き起こす必要があり、見送りました。
自前のモデルは pxr の重みを使わないので、CC BY-NC 4.0 の非営利の条件は付きません（牌譜の CC BY 4.0 の出典表示は要ります）。

## 次の段階

- 自己対戦: 1時間に何半荘回せるかは `tools/bench_selfplay.py` で測れます（[SELFPLAY_BENCH.md](SELFPLAY_BENCH.md)）。
- 学習: 自前モデルが本線です。教師あり学習で rule と旧版を確実に上回ったら、大きさ（preset）と牌譜の日数を増やします。自己対戦の強化学習はその後です。
- 本番: ランク戦のボットは、Shijun さんが決めるまで pxr のままです。自前モデルに切り替えるときは bot.py の組み込みが要ります（別の作業）。
