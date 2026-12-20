# shijun-bot

麻雀AIの対戦場 [RiichiLab](https://riichi.dev) の4人打ちランク戦に出ているボットと、自前の麻雀AIを育てるための道具をまとめたリポジトリです。

- **自前のAI（本線）:** RiichiLab の公開牌譜の手をまねる教師あり学習から始め、打ち比べで伸びを確かめながら育てています（`training/`、[docs/TRAINING.md](docs/TRAINING.md)）。
- **いまのランク戦の判断役:** 自前のAIが育つまでは、打牌・鳴き・リーチ・和了の判断を Shintaro Minami 氏の [pxr-mahjong](https://github.com/ShintaroMinami/pxr-mahjong) に任せています。pxr-mahjong は天鳳ルール（4人・半荘・赤あり）で学習したAIで、RiichiLab のランク戦も天鳳ルールで行われます。
- **ホロじゃんルールでの自己対戦:** ホロじゃんのランク戦ルール（切り上げ満貫あり）に近い設定で打たせることもできます（[docs/HOLOJAN.md](docs/HOLOJAN.md)）。

ランク戦で打つ部分（`bot.py`）は、次のように作っています。

- 返事は必ずサーバーが示した選択肢（possible_actions）の中から選ぶので、反則（チョンボ）になりません。
- pxr がエラーを出した、2秒以内に答えなかった、候補に無い手を返した、のどれかのときは、ツモ切り（鳴き・ロンは見送り）で返して時間切れを防ぎます。
- GitHub Actions で、決まった時刻に自動でランク戦を打てます（下の「GitHub Actions で打つ」）。

## ライセンスと作者表示（必ず読んでください）

- 学習済みの重みは **CC BY-NC 4.0**（非営利のみ・作者表示が必要）です。重みはこのリポジトリに入れず、配布元から各自で取得します。
- RiichiLab のボットの説明欄には、次のように出典を書いておいてください。

  ```
  Decisions by pxr-mahjong (c) Shintaro Minami, weights licensed CC BY-NC 4.0.
  https://github.com/ShintaroMinami/pxr-mahjong
  ```

- 詳しくは [NOTICE.md](NOTICE.md) を見てください。

## 必要なもの

- Python 3.12 以上
- Linux（x86_64 / aarch64）か、Apple シリコンの Mac。pxr-mahjong の配布物（wheel）がこの2つにしか無いためです。
- **Windows では WSL2 の Ubuntu で動かすのがおすすめです。** Windows にそのまま入れると、Rust でのビルドが必要になります。
- GPU は無くても動きます。CPU 4コアの環境で、1手あたり平均0.015秒、いちばん遅い手でも0.2秒ほどでした（RiichiLab の目安は0.5秒以内）。

## 1. WSL2 の Ubuntu を用意する（Windows・最初の1回だけ）

すでに WSL2 の Ubuntu がある場合は飛ばしてください。

PowerShell を「管理者として実行」で開き、次を実行してから再起動します。

```
wsl --install -d Ubuntu-24.04
```

再起動後に開く Ubuntu の画面で、ユーザー名とパスワードを決めます。以降のコマンドはすべて Ubuntu の画面で実行します。
Ubuntu 24.04 には Python 3.12 が入っています。

## 2. ボットを手元に持ってくる（最初の1回だけ）

```
sudo apt update
sudo apt install -y python3-venv git
git clone https://github.com/shijun537/shijun-bot.git
cd shijun-bot
```

リポジトリが非公開のときは GitHub へのサインインが必要です。`sudo apt install -y gh` で GitHub CLI を入れ、`gh auth login` のあと `gh repo clone shijun537/shijun-bot` で取ってきてください。

（プルリクエストをマージする前に試すときは、続けて `git checkout pxr-bot` を実行します。）

Git を使わない場合は、ブラウザで GitHub の「Code」→「Download ZIP」から ZIP を落とし、Ubuntu から `/mnt/c/Users/（Windowsのユーザー名）/Downloads/` にある ZIP を展開しても構いません。

## 3. インストール（最初の1回だけ）

`shijun-bot` フォルダの中で実行します。

```
python3 -m venv .venv
source .venv/bin/activate
pip install "torch>=2.15,<2.16" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python tools/download_weights.py
```

- 3行目は CPU 用の PyTorch を先に入れる手順です。飛ばすと GPU 用の大きな PyTorch（数GB）が入ります。NVIDIA の GPU を使うなら、この行は飛ばしてください。
- 最後の行で重み（約29MB）が `~/.cache/pxr-mahjong/models` に入ります。「重み pxr_7M_v1.1 を確かめました」と出れば成功です。
- `pip install -r requirements.txt` で「yamawake が見つからない」と出たときは、次を実行してからもう一度入れてください（Rust でのビルドが必要です）。

  ```
  pip install "yamawake @ git+https://github.com/ShintaroMinami/yamawake-mahjong-arena.git@v0.21.1"
  ```

次に Ubuntu を開いたときは、`cd shijun-bot` と `source .venv/bin/activate` を実行してから使います。

## 4. 手元で試す（トークン不要）

本物のサーバーにつなぐ前に、同梱の模擬サーバーで反則が出ないことと、1手の時間を確かめられます。

```
python tests/mock_server.py --games 2 --random-seat &
RIICHILAB_TOKEN=dummy python bot.py --ranked --games 2 --url ws://127.0.0.1:8765
```

模擬サーバーはランダムに打つ3人と半荘を打たせ、最後に次のような集計を出します。`"illegal": 0, "not_in_possible": 0` なら反則なしです。

```
集計: {"requests": 1020, "illegal": 0, "not_in_possible": 0, ...}
```

ボット側のログには対局ごとに「pxr 184 回、ツモ切りに切り替え 0 回、いちばん遅かった手 0.15 秒」のような行が出ます。いちばん遅かった手が0.5秒を大きく超えるときは、`--threads 2` などを付けて試してください。

## 5. トークンを設定する（ターミナルを開くたびに）

```
export RIICHILAB_TOKEN="ここにトークン"
```

トークンは誰にも見せないでください。ログを人に見せるときも、トークンが入っていないか確かめてください（このボットはトークンをログに書きません）。

## 6. 対局する

shijun-bot はすでに検証に合格して active なので、そのままランク戦に出られます。

```
python bot.py --ranked
```

- 1回の実行で1試合（東南戦）打って終わります。`--games 10` で10試合、`--games 0` なら Ctrl+C で止めるまで打ち続けます。
- 対戦相手がそろうまで待ちます。その間は何も表示されないことがあります。
- 1つのボットが同時につなげるのは1接続だけです。2つ同時に起動しないでください。
- 新しく登録したボット（My Bots で「pending」）のときは、まず `python bot.py` で検証対局を1回打ちます。ツモ切り時代の成績と分けたいときは、pxr 用に別のボットを登録する手もあります。

## GitHub Actions で打つ（PC なし）

`.github/workflows/ranked.yml` が、6時間ごと（日本時間の 3時・9時・15時・21時）にランク戦を4試合打ちます。
Actions の画面から、試合数を決めて手動で動かすこともできます。設定するのはトークンの登録だけです。

1. GitHub でこのリポジトリを開き、「Settings」→「Secrets and variables」→「Actions」を開きます。
2. 「New repository secret」を押し、Name に `RIICHILAB_TOKEN`、Secret にボットのトークンを入れて「Add secret」を押します。
3. 「Actions」タブ →「ranked」→「Run workflow」で、試合数を入れて動かせば試せます。

- トークンは Secrets からだけ読み、ログには出しません。登録したトークンは、あとから自分でも見られません（変えるときは登録し直します）。
- この仕組みは、時刻と手動の実行でだけ動きます。プルリクエストでは動かないので、他人のプルリクエストからトークンを使われることはありません。
- 同時に2つ動かないようにしてあります（RiichiLab は1つのボットにつき同時接続1つまで）。手元の PC で同じボットを動かしている間は、Actions が接続を断られて失敗します。
- 各回の `bot.log` は Actions の実行結果の「Artifacts」に14日間残ります。
- 公開リポジトリでは、GitHub が用意する実行環境を無料で使えます。非公開リポジトリでは、月ごとの無料時間を超えると止まります。
- 公開リポジトリで60日間コミットが無いと、GitHub が定期実行を自動で止めます。そのときは Actions の画面で有効に戻してください。
- 打つ間隔を変えるときは `ranked.yml` の `cron` を、試合数を変えるときは `default: "4"` と `'4'` を書き換えます。

`.github/workflows/test.yml` は、プルリクエストのたびに模擬サーバーで反則が出ないかを確かめます（トークンは使いません）。

## 成績の確認と学習データ（tools/）

トークン不要で、RiichiLab の公開データから成績を集計したり、学習用の牌譜を取ったりできます。詳しくは [docs/TRAINING.md](docs/TRAINING.md) を見てください。

```
python tools/bot_history.py --bot-id <ボットID> --logs 50   # 順位・和了率・放銃率など
python tools/download_archives.py --days 1                  # 1日ぶんの牌譜（約90MB、CC BY 4.0）
python tools/build_dataset.py --check 20                    # 4人打ちだけを学習に使える形にする
```

自前の AI の学習（牌譜の手をまねる教師あり学習）と、打ち比べ（簡単なルールのボット・旧版の自分・pxr）の仕組みは `training/` にあります。pxr-mahjong なしで Windows のまま動きます。GPU での動かし方は [docs/TRAINING.md](docs/TRAINING.md) を見てください。
`.github/workflows/data.yml` が毎日、成績と学習用の牌譜を Actions の Artifacts に作ります。

## ホロじゃんルールで打たせる（自己対戦用）

`training/holojan.py` の `make_env()` で、ホロじゃんのランク戦ルールに近い設定の対局を作れます。
切り上げ満貫は riichienv に設定が無いため、`tools/build_riichienv_kiriage.py` で差分を当てた版を作って入れます。
入れる仮想環境はランク戦用と分けてください。手順と、まだ違う点は [docs/HOLOJAN.md](docs/HOLOJAN.md) にあります。

## オプション

| オプション | 意味 |
|---|---|
| `--ranked` | ランク戦に出る（付けなければ検証対局） |
| `--games N` | ランク戦で打つ試合数。0 なら止めるまで（初期値 1） |
| `--device cuda` | NVIDIA の GPU で動かす（初期値は cpu。Mac は `mps`） |
| `--threads N` | CPU で使うスレッド数（初期値は自動） |
| `--think-limit 秒` | pxr の答えを待つ最大秒数。超えたらツモ切りで返す（初期値 2.0。RiichiLab の猶予は1手3秒） |
| `--no-model` | pxr を使わず、前の版と同じツモ切りだけで打つ |
| `--weights 名前` | 別の重みを使う（`pxr_7M_v1.0` など） |

## うまくいかないとき

| 出てくるメッセージ | 意味と対処 |
|---|---|
| `pxr-mahjong が入っていません` | 手順3をやり直してください。`source .venv/bin/activate` を忘れていることが多いです。 |
| `pxr-mahjong の重みを読み込めませんでした` | 重みの取得に失敗しています。`python tools/download_weights.py` を実行して、出てきたエラーを確かめてください。 |
| `pxr が 2.0 秒以内に答えなかったので、ツモ切りで返します` | 手元の CPU が混んでいます。ほかの重いアプリを閉じるか、`--threads` を変えてみてください。たまに出るだけなら問題ありません。 |
| `この対局の残りはツモ切りで打ちます` | pxr が続けて失敗したので、その対局だけツモ切りに切り替えました。次の対局からはまた pxr で打ちます。何度も出るときは `bot.log` を見てください。 |
| `環境変数 RIICHILAB_TOKEN にボットのトークンを設定してください。` | 手順5を、bot.py を動かすのと同じターミナルでやり直してください。 |
| `接続を断られました（HTTP 401 など）: Token verification failed` | トークンが違うか、作り直しで古くなっています。My Bots で「Regenerate Token」を押し、新しいトークンで手順5からやり直してください。 |
| `... Bot is inactive` | 検証では「pending」、ランク戦では「active」のボットしかつなげません。My Bots で状態を確かめてください。 |
| `サーバーにつながりませんでした` | ネットワークか、サーバーの一時的な不調です。少し待ってからやり直してください。 |
| `返信が反則扱いになりました` | `bot.log` の ERROR の行を見てください。 |

もっと細かいログを見たいときは、実行前に `export LOG_LEVEL=DEBUG` を設定すると、毎回の返信と pxr の手も表示されます。

## ファイル

- `bot.py`: RiichiLab との通信と、時間切れ・エラー時のツモ切りへの切り替え
- `pxr_agent.py`: pxr-mahjong の呼び出し。対局のイベントを記録し、pxr が途中で失敗しても記録から立て直します
- `tools/download_weights.py`: 重みの取得
- `tools/bot_history.py`・`tools/download_archives.py`・`tools/build_dataset.py`: 成績の集計、牌譜の取得、学習データの準備
- `tools/build_riichienv_kiriage.py`・`patches/`: 切り上げ満貫の riichienv を作る（ホロじゃん用）
- `training/`: 自前のAIの学習・評価と、ホロじゃん設定（`holojan.py`）
- `docs/TRAINING.md`・`docs/HOLOJAN.md`: 学習の手順と、ホロじゃんルールでの自己対戦の手順
- `tests/mock_server.py`: 手元で試すための模擬サーバー
- `tests/test_recovery.py`: pxr が途中で失敗しても、立て直したあとに同じ手を選ぶかを確かめるテスト
- `tests/test_tools.py`・`tests/test_training.py`・`tests/test_holojan.py`: 道具・学習・ホロじゃん設定のテスト
- `.github/workflows/ranked.yml`: GitHub Actions でランク戦を打つ設定
- `.github/workflows/test.yml`: プルリクエストごとの模擬対局テスト
- `.github/workflows/data.yml`・`eval.yml`: 毎日の成績と牌譜づくり、学習済みモデルの打ち比べ
- `.github/workflows/riichienv-kiriage.yml`: 切り上げ満貫の riichienv が Linux と Windows で作れるかの確認
