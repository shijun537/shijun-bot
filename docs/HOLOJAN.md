# ホロじゃんのルールで自己対戦させる

RiichiLab のランク戦は天鳳ルールですが、自前の AI をホロじゃんのランク戦ルールで打たせたいときのための手順です。
対局エンジンの RiichiEnv（riichienv）には天鳳と雀魂の設定が入っていて、雀魂の設定を少し変えるとホロじゃんにほぼ合います。
ただし「切り上げ満貫」だけは設定が無いので、riichienv に小さな差分を当てて自分で作り直します。

ランク戦に出す bot.py と pxr-mahjong は天鳳ルールのままで、この手順の影響を受けません。

## ホロじゃんとどこまで合うか

| 項目 | 合わせ方 |
|---|---|
| ダブロン・トリロン（三家和の流局なし）、積み棒と供託の上家取り、親が和了者にいれば連荘 | 雀魂の設定のまま |
| ダブル役満（四暗刻単騎・大四喜・純正九蓮宝燈）。国士十三面はシングル | 雀魂の設定から国士十三面だけ戻す |
| 国士無双の暗槓への槍槓 | 雀魂の設定のまま |
| 包（大三元・大四喜）がほかの役満と複合したとき、包の人は包の役満の分だけ払う | 雀魂の設定のまま |
| 切り上げ満貫（30符4翻・60符3翻を満貫） | **差分を当てた riichienv が必要**（このページの手順） |
| トビ（0点ちょうどは続行）、オーラスのアガリやめ・テンパイやめ、供託はトップ、同点は起家に近い方が上 | 最初から同じ |
| リーチは1000点以上で自分のツモが残っているときだけ、フリテンリーチ可、リーチ後の暗槓は待ちが変わらないときだけ | 最初から同じ |
| 喰いタン・後付けあり、喰い替えなし、途中流局4種、流し満貫、テンパイ連荘、数え役満13翻、役満の複合 | 最初から同じ |
| 槓ドラをめくる時機（暗槓はすぐ、明槓・加槓は打牌の後、明槓・加槓の嶺上開花ではそのカンのドラは乗らない） | 最初から同じ |

### まだ違うところ

- **包のロンの積み棒:** riichienv では包の人が払い、ホロじゃんは放銃者が払います。
- **純カラ:** 待ち牌4枚をすべて自分で持っている形は、riichienv ではテンパイになりません（リーチできず、流局してもノーテン）。ホロじゃんはテンパイ扱いです。
- 確かめていない点: 1位必要点数（30000点）に届かないときの延長戦（ホロじゃんは半荘戦なら西場までのサドンデス）が riichienv の西入と同じ形か、天和の和了牌の取り方、槍槓のときの槓ドラ。
- holojan-guide の `site/src/data/holojan-rules.csv` で分かった点: 配給原点 25000点・25000点返し（オカなし）、1位必要点数 30000点、赤ドラ3枚、順位ウマ 5-15。riichienv の配給原点（25000点）とアガリやめの点数（30000点）はこれと同じです。

どれも出ることがまれか、点数の端数の違いなので、打ち方の学習への影響は小さいと見ています。

## 1. 準備（最初の1回だけ）

riichienv は Rust で書かれているので、作り直すには Rust が要ります。

### Windows（PowerShell）

1. Git と Python 3.12 を入れておきます（docs/TRAINING.md の手順で入っていれば不要です）。
2. https://rustup.rs から `rustup-init.exe` を落として実行します。
   「Visual Studio の C++ ビルドツールが無い」と出たら、案内どおりに入れてください（数GBあります）。
3. PowerShell を開き直し、`cargo --version` で版が出ることを確かめます。

### WSL2 の Ubuntu

```
sudo apt update
sudo apt install -y build-essential git curl python3-venv
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
cargo --version
```

## 2. ホロじゃん用の仮想環境を作る

**切り上げ満貫の版を入れた Python では、天鳳ルールの対局（`training/evaluate.py` や模擬サーバー）も切り上げ満貫で計算されます。**
ランク戦用の `.venv` とは別に、ホロじゃん用の仮想環境を作ってください。

Windows（PowerShell、リポジトリのフォルダで）:

```
py -3.12 -m venv .venv-holojan
.venv-holojan\Scripts\Activate.ps1
pip install torch
pip install -r requirements-train.txt
```

WSL2 の Ubuntu（リポジトリのフォルダで）:

```
python3 -m venv .venv-holojan
source .venv-holojan/bin/activate
pip install torch
pip install -r requirements-train.txt
```

GPU で学習するときは、`pip install torch` の代わりに docs/TRAINING.md にある CUDA 版のコマンドを使います。

## 3. 切り上げ満貫の riichienv を作って入れる

仮想環境を有効にしたまま、リポジトリのフォルダで実行します（Windows も WSL2 も同じです）。

```
python tools/build_riichienv_kiriage.py
```

- riichienv 0.4.12 のソースを `build/` に取ってきて、`patches/riichienv-0.4.12-kiriage-mangan.patch` を当て、作り直して入れます。
- 初回は Rust の部品の取得とビルドで数分〜十数分かかります。
- 入る版の名前は `0.4.12+kiriage` です。`pip show riichienv` で公式版と見分けられます。
- 最後に「切り上げ満貫: OK（30符4翻のロンは子 8000点・親 12000点）」と出れば成功です。

あとから確かめるとき:

```
python tools/build_riichienv_kiriage.py --check
python tests/test_holojan.py --require-kiriage
```

## 4. 使う

```python
from training.holojan import make_env

env = make_env(seed=0, require_kiriage=True)   # 切り上げ満貫の版が入っていなければ止まる
obs = env.reset()
```

GameRule だけ欲しいときは `training.holojan.holojan_rule()` を使います。

このルールで自己対戦させてモデルを育てる手順は docs/HOLOJAN_TRAINING.md にあります。

## riichienv が新しくなったとき

差分は riichienv 0.4.12 用です。次のどれかが起きたら、もう一度手順3を実行してください。

- `pip install -U riichienv` や、`-U` 付きで requirements を入れ直して、公式版に上書きされた
  （`python tools/build_riichienv_kiriage.py --check` で「切り上げ満貫になっていません」と出ます）
- 新しい riichienv に乗り換えたい

新しい版に乗り換えるときは `--version` で版を指定します。

```
python tools/build_riichienv_kiriage.py --version 0.4.13
```

その版用の差分が `patches/` に無いときは 0.4.12 用の差分を試します。
「差分が当たりませんでした」と出たら、riichienv 側で点数計算（`riichienv-core/src/score.rs`）が書き換わっています。
直す中身は「満貫に切り上げる境目を `bp > 2000` から `bp >= 1920` にする」1か所なので、新しい版に合わせて差分を作り直してください。

GitHub の Actions にある `riichienv-kiriage` を手動で動かすと、この手順が Linux と Windows の両方で通るかを確かめられます。

## ライセンス

riichienv は Apache-2.0 です。ここで作る版は、riichienv の `score.rs` と `tests.rs` を書き換えた改変版です。
自分で使うぶんには何も要りません。作った wheel を人に配るときは、riichienv のライセンス文を付け、書き換えたことを明記してください（NOTICE.md）。
