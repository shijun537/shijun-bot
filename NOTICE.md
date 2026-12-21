# 使っているもののライセンス

## pxr-mahjong（判断に使うAI）

- 作者: Shintaro Minami
- リポジトリ: https://github.com/ShintaroMinami/pxr-mahjong
- コード: MIT License
- 学習済みの重み（pxr_7M_v1.1.pt など）: Creative Commons Attribution-NonCommercial 4.0 International（CC BY-NC 4.0）
  - 営利目的には使えません。
  - 使うときは作者名と出典を示す必要があります。
  - 全文: https://creativecommons.org/licenses/by-nc/4.0/legalcode

重みのファイルはこのリポジトリには入れていません。`tools/download_weights.py` か、
bot.py の初回起動のときに、配布元（pxr-mahjong の GitHub Releases）から各自で取得します。

## Miai 麻雀（training/miai_player.py で打ち比べの相手に使う）

- 推論エンジン mikiri: https://github.com/nanomena/mikiri （MIT License、作者 nanomena）。このリポジトリには入れず、各自でビルドします。
- 重み（riichi-4p-2612.safetensors など）: Miai Model License 1.0（mikiri の v2612 のリリースに MODEL-LICENSE.txt）。このリポジトリには入れません。
  - 商用を含めて使えます。重み（そこから作ったモデルを含む）を配るときは、同じライセンスで渡し、「Miai Mahjong by nanomena」と https://riichi.miai.moe/ を書き、変更点を書く必要があります。
  - Miai の手や確率を手本にして学ぶと蒸留（派生モデル）にあたります。このリポジトリの学習では Miai の手を手本にせず、打ち比べと卓の相手だけに使います。
- training/miai_player.py はこのリポジトリで書いたコードで、mikiri のコードは写していません（Python から mikiri の公開の窓口を呼ぶだけです）。

## RiichiLab の牌譜（tools/ で取得するデータ）

- 出典: RiichiLab（https://riichi.dev）
- 2026-12-13 00:00 UTC 以降に終わった対局の牌譜: Creative Commons Attribution 4.0 International（CC BY 4.0）
  - 公開・再配布するときは「RiichiLab (riichi.dev)」の名前、ライセンスへのリンク、変更点を書く必要があります。
  - 条件: https://riichi.dev/terms ・ 全文: https://creativecommons.org/licenses/by/4.0/legalcode
- それより前の牌譜は個人の非商用の研究にしか使えず、再配布もできないため、tools/ は取りません。
- 牌譜はこのリポジトリには入れません（data/ は Git の対象外）。取得した場所に ATTRIBUTION.md を書き出します。

## 参考にした資料

- lisbun/lisjong-arena（MIT）の docs/riichilab-self-history.md: RiichiLab の対局履歴 API と牌譜の URL の形を知るために読みました。コードは写していません。
- smly/RiichiEnv（Apache-2.0）: 牌譜の再生（MjaiReplay）を pip で入る riichienv パッケージから使います。

## patches/ と、切り上げ満貫の riichienv

- `patches/riichienv-0.4.12-kiriage-mangan.patch` は、RiichiEnv（https://github.com/smly/RiichiEnv 、Apache-2.0）の
  `riichienv-core/src/score.rs` と `riichienv-core/src/tests.rs` を書き換える差分です（30符4翻・60符3翻を満貫にする）。
- `tools/build_riichienv_kiriage.py` で作る riichienv は、この差分を当てた改変版で、版名に `+kiriage` を付けます。
- 改変版の wheel を人に配るときは、Apache-2.0 の条件に従い、ライセンス文（http://www.apache.org/licenses/LICENSE-2.0）を付け、
  RiichiEnv を書き換えたことを明記してください。

## このリポジトリのコード

bot.py、pxr_agent.py、training/、tests/、tools/、docs/、.github/ は shijun-bot のために書いたコードで、pxr-mahjong のコードは含みません。
動かすと pxr-mahjong の重みを使うので、その使い方は上の CC BY-NC 4.0 の条件（非営利・作者表示）に従います。

## training/ で学習したモデル

training/ のコードはこのリポジトリで書いたもので、Mortal（AGPL-3.0）や pxr-mahjong のコードは写していません。
pxr-mahjong の重みも使いません（形が違うため読み込めません）。評価で pxr と打ち比べるときだけ、pxr を相手として動かします。
RiichiLab の牌譜（CC BY 4.0）で学習したモデルを公開するときは、学習に RiichiLab (riichi.dev) の牌譜を使ったことを書いておいてください。

## tileeff/（牌効率の計算）

tileeff/ と tests/test_tileeff.py は shijun-bot のために書いたコードで、他のプロジェクトのコードは含みません。
使うのは numpy（BSD-3-Clause）だけです。考え方は次の公開資料を参考にしました（コードは写していません）。

- Cryolite「結局のところ，麻雀における向聴数とは数学的かつ構成的にどう定義されるのか？」（Qiita, 2025）: 向聴数を「置換数 − 1」とする定義
- つるくも「ネット上の向聴数計算アルゴリズムの知見に勝手に補足する」（Zenn, 2024）: 和了形までの距離で測る方式（tomohxx 氏の考え方）の解説
- X. Yan, Y. Li, S. Li, arXiv:2108.06832 (2021): 見えている牌を考える向聴数
- N. Mizukami, Y. Tsuruoka, IEEE CIG 2015 / M. Kurita, K. Hoki, IEEE ToG 13(1), 2021: 一人麻雀でのテンパイ・和了の見積もり

tomohxx/necessary-and-unnecessary-tiles（GPL-3.0）のコードは使っていません。
テストでは、入っていれば riichienv（Apache-2.0）の向聴数と突き合わせますが、tileeff 自体は riichienv を使いません。
