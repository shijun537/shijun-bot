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

## pxr 型のモデル（training/model_pxr.py）

- pxr-mahjong（Shintaro Minami 氏、https://github.com/ShintaroMinami/pxr-mahjong 、コードは MIT License）の
  「PxR（player × river）」の考え方を参考に、このリポジトリの入力と出力に合わせて書き直したものです。
  参考にした点: 河の牌を1枚ずつのセルとして持つこと、「席 × 牌の種類」の読み取りトークンが河に注意を向けること、
  萬筒索を区別しない牌どうしの関係を注意の足し算に使うこと、手の牌と読み取りトークンを合わせた自己注意。
  コードは写しておらず、大きさ・特徴・出力の形もこのリポジトリ用です。
- pxr-mahjong の学習済みの重み（CC BY-NC 4.0）は使っていません。形が違うので読み込むこともできません。
- pxr-mahjong の MIT License の表示: Copyright (c) 2026 Shintaro Minami

## このリポジトリのコード

bot.py、pxr_agent.py、training/、tests/、tools/、docs/、.github/ は shijun-bot のために書いたコードで、pxr-mahjong のコードは含みません。
動かすと pxr-mahjong の重みを使うので、その使い方は上の CC BY-NC 4.0 の条件（非営利・作者表示）に従います。

## training/ で学習したモデル

training/ のコードはこのリポジトリで書いたもので、Mortal（AGPL-3.0）や pxr-mahjong のコードは写していません。
pxr-mahjong の重みも使いません（形が違うため読み込めません）。評価で pxr と打ち比べるときだけ、pxr を相手として動かします。
RiichiLab の牌譜（CC BY 4.0）で学習したモデルを公開するときは、学習に RiichiLab (riichi.dev) の牌譜を使ったことを書いておいてください。
