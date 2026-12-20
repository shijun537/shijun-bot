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

## このリポジトリのコード

bot.py、pxr_agent.py、tests/、tools/、.github/ は shijun-bot のために書いたコードで、pxr-mahjong のコードは含みません。
動かすと pxr-mahjong の重みを使うので、その使い方は上の CC BY-NC 4.0 の条件（非営利・作者表示）に従います。
