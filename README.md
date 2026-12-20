# shijun-bot

麻雀AIの対戦場 [RiichiLab](https://riichi.dev) の4人打ちランク戦に出ているボットです。
打牌・鳴き・リーチ・和了の判断は、Shintaro Minami 氏の [pxr-mahjong](https://github.com/ShintaroMinami/pxr-mahjong) に任せています。
pxr-mahjong は天鳳ルール（4人・半荘・赤あり）で学習したAIで、RiichiLab と同じルールを前提にしています。

このリポジトリにあるのは、RiichiLab のサーバーと pxr-mahjong をつなぐ部分です。

- 返事は必ずサーバーが示した選択肢（possible_actions）の中から選ぶので、反則（チョンボ）になりません。
- pxr がエラーを出した、2秒以内に答えなかった、候補に無い手を返した、のどれかのときは、ツモ切り（鳴き・ロンは見送り）で返して時間切れを防ぎます。
- 決まった時刻のランク戦は、手元の Windows PC のタスクスケジューラで打たせます（下の「決まった時刻に打つ」）。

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
git clone https://github.com/shijun537/shijun-oshijong-ai.git shijun-bot
cd shijun-bot
```

リポジトリが非公開のときは GitHub へのサインインが必要です。`sudo apt install -y gh` で GitHub CLI を入れ、`gh auth login` のあと `gh repo clone shijun537/shijun-oshijong-ai shijun-bot` で取ってきてください。

リポジトリの名前は shijun-bot から shijun-oshijong-ai に変わりましたが、手元のフォルダ名は `shijun-bot` のままで使います（このあとの手順と、タスクスケジューラの設定もこの名前が前提です）。前の名前で取ってきたフォルダもそのまま動きます。取ってくる先を新しい名前にそろえるときは、フォルダの中で `git remote set-url origin https://github.com/shijun537/shijun-oshijong-ai.git` を実行します。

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

## 決まった時刻に打つ（Windows のタスクスケジューラ）

手元の Windows PC で、毎日決まった時刻にランク戦を打たせられます。ボットは WSL2 の Ubuntu の中で動き、PC がついていてログオンしている間だけ打ちます。
先に手順1〜4を済ませ、Ubuntu の `~/shijun-bot` に `.venv` ができている状態にしておきます。

1. PowerShell（管理者でなくてよい）で、トークンを Windows のユーザー環境変数に入れます。`ここにトークン` を置き換えてください。

   ```
   [Environment]::SetEnvironmentVariable("RIICHILAB_TOKEN", "ここにトークン", "User")
   ```

2. 同じ PowerShell で、タスクを登録します。`（Ubuntuのユーザー名）` は Ubuntu で `whoami` と打つと出る名前です。

   ```
   cd \\wsl.localhost\Ubuntu-24.04\home\（Ubuntuのユーザー名）\shijun-bot\tools\windows
   powershell -ExecutionPolicy Bypass -File .\register_ranked_task.ps1
   ```

   毎日 3:00・9:00・15:00・21:00 に4試合ずつ打つタスク「shijun-bot ranked」ができます。時刻と試合数は `-Times 09:00,21:00 -Games 2` のように変えられます。

3. すぐ試すときは `Start-ScheduledTask -TaskName 'shijun-bot ranked'` を実行し、Ubuntu の `~/shijun-bot/bot.log` を見ます。

- トークンは、タスクが動くたびにユーザー環境変数から読み、その回だけ Ubuntu に渡します。スクリプトにもタスクにも書き込みません。ただし、ユーザー環境変数はこの Windows アカウントでログオンできる人なら見られます。
- 前の回が終わっていないときは、次の回を飛ばします。PC が止まっていた時刻の回は、つけたときに1回だけ動きます。
- タスクを消すときは `powershell -ExecutionPolicy Bypass -File .\register_ranked_task.ps1 -Remove` です。
- Ubuntu の名前が違うとき（`wsl -l` で確認）は `-Distro`、フォルダが違うときは `-RepoDir` で指定します。

## GitHub Actions で打つ（手動）

`.github/workflows/ranked.yml` で、PC なしでもランク戦を打てます。非公開リポジトリの無料時間を使い切らないよう、決まった時刻の自動実行はせず、手動のときだけ動きます。

1. GitHub でこのリポジトリを開き、「Settings」→「Secrets and variables」→「Actions」を開きます。
2. 「New repository secret」を押し、Name に `RIICHILAB_TOKEN`、Secret にボットのトークンを入れて「Add secret」を押します。
3. 「Actions」タブ →「ranked」→「Run workflow」で、試合数を入れて動かします。

- トークンは Secrets からだけ読み、ログには出しません。登録したトークンは、あとから自分でも見られません（変えるときは登録し直します）。
- プルリクエストでは動かないので、他人のプルリクエストからトークンを使われることはありません。
- RiichiLab は1つのボットにつき同時接続1つまでです。PC のタスクと Actions が同時に動くと、あとからつないだ方が断られて失敗します。
- 各回の `bot.log` は Actions の実行結果の「Artifacts」に14日間残ります。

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
- `tests/mock_server.py`: 手元で試すための模擬サーバー
- `tests/test_recovery.py`: pxr が途中で失敗しても、立て直したあとに同じ手を選ぶかを確かめるテスト
- `.github/workflows/ranked.yml`: GitHub Actions でランク戦を打つ設定
- `.github/workflows/test.yml`: プルリクエストごとの模擬対局テスト
