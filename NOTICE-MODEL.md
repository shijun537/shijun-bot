# モデルを公開するときのクレジットとライセンス表示（下書き）

> **下書きです。法的な助言ではありません。** 公開の前に、下に挙げた各ライセンスの本文を読み、
> 公開する版の実際の学習設定と合っているかを確かめてから使ってください。
> コードや牌譜そのものの表示は [NOTICE.md](NOTICE.md) にあります。このファイルは、学習した**モデルの重み**を
> 公開・配布するときに添える表示の下書きです。

対象: このリポジトリの `training/` と `selfplay/` で育てた shijun-oshijong-ai のモデルの重み（ホロじゃん用を含む）。

## 1. このモデルの重みのライセンス

**TODO（Shijun さんが選ぶ）:** 重みを公開するときのライセンスはまだ決めていません。

選ぶときのメモ:

- 学習データの RiichiLab の牌譜は CC BY 4.0 で、継承（ShareAlike）の条件はありません。
  表示（下の 2.）を守れば、重みのライセンスは自由に選べます。
- 下の 3. のとおり Miai を相手と評価にだけ使う限り、重みに Miai Model License はかかりません。
  Miai の手や確率を手本にした（蒸留した）版を出すときは、その版は Miai Model License 1.0 で出す必要があります。
- pxr-mahjong の重み（CC BY-NC 4.0）は使っていないので、非営利の条件はかかりません（下の 4.）。

## 2. 学習データ: RiichiLab の牌譜（CC BY 4.0）

RiichiLab の利用条件（https://riichi.dev/terms ）から:

> RiichiLab publishes logs of games that finish on or after December 13, 2026 at 00:00 UTC under CC BY 4.0.
>
> You may use these logs for research, machine learning, redistribution and commercial purposes under the license.
>
> When sharing logs or adaptations, credit RiichiLab (riichi.dev), link to the license and indicate any changes.

> For games that ended before that time, you may use logs for personal, non-commercial research.
> These terms do not grant permission to redistribute those logs or use them commercially.

学習済みモデルが CC BY 4.0 の「adaptation」にあたるかははっきりしないため、あたるものとして表示します。
このリポジトリでは 2026-12-13 00:00 UTC より前に終わった対局の牌譜は取得も学習もしません。

**表示の例（公開する版に合わせて「変更点」を書き直す）:**

```
This model was trained on game logs from RiichiLab (https://riichi.dev),
licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Changes: only games finished on or after 2026-12-13 00:00 UTC were used; logs were converted
to training examples, and only seats of selected players were used as imitation targets
(seats of Miai-family and pxr-based bots were excluded). The logs themselves are not redistributed.

学習には RiichiLab（https://riichi.dev）の牌譜を使いました（CC BY 4.0、
https://creativecommons.org/licenses/by/4.0/ ）。変更点: 2026-12-13 00:00 UTC 以降に終わった対局だけを使い、
学習用の形に変換し、選んだ打ち手の席だけを手本にしました（Miai 系と pxr で打つボットの席は外しました）。
牌譜そのものは配布しません。
```

**公開する版ごとに確かめること:** 学習に使った牌譜の日付の範囲、手本の選び方（`--learn-from` や打ち手の絞り方）、
外した打ち手。

## 3. Miai 麻雀（打ち比べと卓の相手だけ）

- **クレジット:** Miai Mahjong by nanomena（https://riichi.miai.moe/ ）
- 推論エンジン mikiri: MIT License（https://github.com/nanomena/mikiri ）
- 重み（mikiri の v2612 のリリース、`riichi-4p-2612.safetensors` など）: Miai Model License 1.0（同じリリースの `MODEL-LICENSE.txt`）
- Miai の重みと mikiri は、このリポジトリにも、公開するモデルにも入れません。

使い方:

- Miai は、強化学習の卓の相手と、打ち比べ（評価）の相手としてだけ使います。
- Miai の手・確率・評価値は、学習の答え（手本、補助の目標、報酬の基準）に使いません。
- RiichiLab の牌譜で手本にする席からは、Miai 系のボットの席を外します。

Miai Model License 1.0 の第1節（mikiri v2612 のリリースの `MODEL-LICENSE.txt`、2026-12-21 に読んだもの）は、
派生モデル（Derivative Model）を、Miai の重みを改変・ファインチューン・マージ・量子化・枝刈りなどで作り変えたもの、
または次のような蒸留で Miai のふるまいを再現するように学習したもの、と定めています。

> a model trained to reproduce their behavior through knowledge distillation, including by training on their
> move recommendations, action probabilities, evaluations, intermediate representations or synthetic examples

そのうえで、次のものは派生モデルにあたらないとしています。

> Ordinary outputs such as game records, analysis and reports are not Derivative Models. Neither are independent
> software, independently trained models, or models that are merely evaluated against the Models.

このモデルは Miai の重みを作り変えておらず、Miai の推奨手・確率・評価値・中間表現・Miai が作った例を学習の答えにしていません。
強化学習の卓の相手として Miai と打たせることは、上の派生モデルの定義に挙がっていません。
このため、このモデルは独立に学習したモデル、または Miai を相手に評価しただけのモデルにあたり、
Miai Model License はその重みにかからない、と読んでいます。これはこのプロジェクトの読み方で、法的な判断ではありません。

相手として使ったことへの謝辞として、モデルの説明に次の1行を入れることをおすすめします（義務ではないと読んでいます）:

```
Evaluated and trained against Miai Mahjong by nanomena (https://riichi.miai.moe/) as an opponent only;
no Miai moves or outputs were used as training targets.
```

Miai の手や確率を手本にした版（蒸留）を出すと決めた場合は、その版は Miai Model License 1.0 で渡し、
ライセンス文を同梱し、「Miai Mahjong by nanomena」と https://riichi.miai.moe/ を書き、変更点を書く必要があります。

## 4. pxr-mahjong の重み（使わない）

pxr-mahjong（Shintaro Minami 氏）の重みは CC BY-NC 4.0 です。公開するモデルの学習には使いません。

- pxr の重みを読み込んで続きを学ぶことはしません（形も違います）。
- RiichiLab の牌譜で手本にする席からは、pxr で打つボットの席（pxr で打っている間のこのリポジトリのボット ID 918 を含む）を外します。
- ランク戦のボット（`bot.py`）や以前の打ち比べで pxr を動かしていますが、それは公開するモデルの重みには入りません。

## 5. その他

- 学習の環境には riichienv（RiichiEnv、Apache-2.0）と、切り上げ満貫の差分を当てた改変版を使います。
  環境を使うことは重みのライセンスに影響しないと考えています。改変版の wheel を配るときの条件は [NOTICE.md](NOTICE.md) を見てください。
- Mortal（AGPL-3.0）のコードは使っていません。

## 公開前のチェックリスト

- [ ] 1. の重みのライセンスを決め、LICENSE（またはモデルの説明）に書いた
- [ ] 2. の「変更点」を、公開する版の実際の設定に合わせて書き直した
- [ ] 手本の席に Miai 系と pxr で打つボットの席が入っていないことを、学習の記録で確かめた
- [ ] Miai の手・確率・評価値を学習の答えに使っていないことを、公開する版の学習の記録で確かめた
- [ ] 蒸留（Miai を先生にする学習）をしていないことを確かめた

## English summary (draft, not legal advice)

- **Model weights license:** TODO, to be chosen by the author.
- **Training data:** RiichiLab game logs (https://riichi.dev), CC BY 4.0, games finished on or after
  2026-12-13 00:00 UTC only. Credit RiichiLab (riichi.dev), link to the license, and describe changes.
- **Miai Mahjong by nanomena** (https://riichi.miai.moe/; mikiri engine MIT, weights under Miai Model License 1.0,
  mikiri release v2612) is used only as an opponent and evaluator. Its moves are never training targets, and
  Miai-family bots are excluded from imitation. Section 1 of the Miai Model License defines Derivative Models as
  adaptations of the Models or models trained to reproduce their behavior through knowledge distillation, and states
  that "independently trained models, or models that are merely evaluated against the Models" are not Derivative
  Models. Playing against Miai as a reinforcement-learning opponent is not listed as derivative, and Miai's moves,
  probabilities and evaluations are never used as targets, so we read this model as not a Derivative Model.
  This is the project's reading, not legal advice.
- **pxr-mahjong weights (CC BY-NC 4.0)** are not used for training, and pxr-based bots are excluded from imitation.
