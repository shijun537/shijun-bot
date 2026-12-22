# 自己対戦で鍛える（selfplay/）

牌譜をまねて学んだモデル（`training.train` の `best.pt`）を出発点に、自分どうしで打たせて強化学習（PPO）で鍛える仕組みです。
コードはこのリポジトリで書いたもの（MIT）で、pxr の重み（CC BY-NC）や Mortal（AGPL）は使っていません。

まだ土台の段階です。CPU で小さく動くことは確かめましたが、強くなるかどうかは 4060 で長く回して測るまで分かりません。

## 偏りを防ぐ仕組み（なぜ必要か）

自分とだけ打ち続けると、「自分の弱点を突く打ち方」ばかり覚えて、ほかの相手には弱くなることがあります。
それを防ぎ、起きても気づいて戻せるように、次の6つを入れています。

1. **牌譜モデルへの引き寄せ（KL）**: 学習の損失に「牌譜モデルの打ち方からの離れ具合」を足します。人の打ち方から離れすぎると罰が大きくなります。
   `kl_coef` で強さを決め、`kl_target` を入れると離れ具合がその前後に収まるよう自動で調整します。
2. **相手を混ぜる**: 卓の各席に、いまの自分・過去の自分・牌譜モデル・簡単なルールのボットを、`opponent_mix` の割合で座らせます。
   自分のコピーだけに合わせた打ち方では勝てないようにするためです。
3. **全部の版を保存**: `checkpoints/it_00010.pt` のように、保存のたびに残します。どこからでも戻れます。
4. **外の相手だけで評価**: 評価の相手は、いまの自分や過去の自分を使わず、決まった外の相手（`eval_opponents`: ルールのボット・牌譜モデル・旧版の .pt）だけにします。
   配牌を揃えた対局（同じ種の対局を、席を 0→1→2→3 と回して4回）で打つので、運の差が小さくなります。
   RiichiEnv は、同じ種なら打ち方が違っても「n 局目の牌山」が同じになることを確かめています（tests/test_selfplay.py）。種は毎回同じなので、版どうしも同じ条件で比べられます。
5. **いちばん良い版と巻き戻し**: 評価がいちばん良い版を `best.pt` と `best.json` に残します（最初は牌譜モデルそのもの）。
   牌譜モデルより「誤差の2倍（`eval_z`）」以上悪い評価が `rollback_after` 回続くと、自動で `best.pt` の重みに戻し、引き寄せを強めます。悪かった版は「過去の自分」の相手からも外します。
   「いちばん良い版」は測った平均順位がいちばん小さい版なので、評価の局数が少ないと運で選ばれることがあります。最後は 5. の打ち比べで確かめてください。
6. **離れ具合の記録**: 毎回 `log.jsonl` に、牌譜モデルとの KL、いちばん良い手が牌譜モデルと同じだった割合（agreement）、
   選ぶ手の種類の割合（打牌・立直・鳴き・和了・見送り）を、自分と牌譜モデルで並べて残します。KL が `kl_warn` を超えると画面に注意が出ます。

報酬は終局の順位です（`rank_reward`、初期値は 1位 +1・2位 +1/3・3位 −1/3・4位 −1 で、平均順位を下げるのと同じ向き）。
`reward_mode=uma_oka` にすると、ウマ・オカ込みの順位点を報酬にします（`selfplay/reward.py`、docs/HOLOJAN_TRAINING.md）。
局ごとの点の動きを少し足すこともできます（`point_reward_scale`、初期値 0）。Suphx のような「局ごとに最終順位を予想する仕組み」はまだ入れていません。

## ルール

`ruleset` で選びます。学習と評価は必ず同じルールで打ちます。

| ruleset | 中身 | 使いどころ |
| --- | --- | --- |
| `tenhou`（初期値） | 天鳳ルール。RiichiLab のランク戦と同じ | ランク戦のボット |
| `holojan` | 雀魂の設定から国士十三面をシングル役満に戻したもの。切り上げ満貫は、`tools/build_riichienv_kiriage.py` で作った riichienv を入れたときだけ有効（`--set require_kiriage=true` で、無いときは止める） | 何切るアプリ |

ホロじゃんのモデルを育てる手順（順位点の報酬・毎日の牌譜の混ぜ方）は docs/HOLOJAN_TRAINING.md にあります。

## まず CPU で試す（数分）

```
python tests/test_selfplay.py
```

最後に「すべて OK」と出れば、仕組みは動いています。学習していない小さなモデルで通すだけなので、強さは分かりません。

自分の牌譜モデルで小さく回すとき:

```
python -m selfplay.train --config selfplay/configs/tiny_cpu.json --init runs/try/best.pt --out runs/sp-try
```

## Windows + RTX 4060 で回す

docs/TRAINING.md の「Windows で GPU を使って学習する」の 1〜4 で、GPU 用の PyTorch と riichienv が入った仮想環境を作ってから:

1. 牌譜モデルを用意する（docs/TRAINING.md の 5〜6）。以下では `runs/v1/best.pt` とします。
2. 仕組みの確認:

   ```
   .venv-train\Scripts\Activate.ps1
   $env:PYTHONUTF8 = "1"
   python tests/test_selfplay.py
   ```

3. 自己対戦を始める:

   ```
   python -m selfplay.train --config selfplay/configs/rtx4060.json --init runs/v1/best.pt --out runs/sp1
   ```

   - 最初に、出発点（牌譜モデル）を外の相手と打たせて基準を測ります（`eval_deals` 50 なら相手ごとに 200 局）。
   - そのあと「64 半荘打つ → 学ぶ」をくり返し、10 回ごとに保存、保存 2 回ごとに評価します。
   - Ctrl+C で止めても、同じコマンドに `--resume` を付けると続きから始まります。
4. 様子を見る。PowerShell で最新の記録を見るには:

   ```
   Get-Content runs\sp1\log.jsonl -Tail 3
   Get-Content runs\sp1\best.json
   ```

   - `kl_imitation` がじわじわ増え続けるなら、牌譜モデルから離れていっています。評価が下がっていなければ問題ありません。
   - 評価の `status` が `bad` なら、牌譜モデルよりはっきり弱くなっています。続くと自動で戻ります。
   - `games_per_hour` が 1 時間に打てた半荘の数です。
5. 強さを確かめる。`best.pt` は今までの評価の道具でそのまま使えます:

   ```
   python -m training.evaluate --candidate runs/sp1/best.pt --opponent runs/v1/best.pt --games 400
   ```

   平均順位が 2.50 より小さく、差が ± の2倍より大きければ、牌譜モデルより強くなっています。

### 4060 の設定について

`selfplay/configs/rtx4060.json` の数値は、論文（Mahjax の BC→PPO＋KL など）を参考にした出発点で、4060 ではまだ測っていません。

- GPU のメモリ不足と出たら `--set minibatch=512` か `--set parallel_games=32` にします。
- 速さを決めるのは、多くの場合 CPU 側の対局の進行です。何半荘回せるかは別に用意する速さの計測で確かめます。
- 1 回 64 半荘の判断（約3万場面）を学習の前にメモリに貯めるので、RAM を 1GB ほど使います。
- 保存した版は 1 つ数十MB です（`gpu` の大きさのモデルで約25MB）。3000 回・10 回ごとの保存で約 7.5GB になります。要らない版は手で消して構いません（`best.pt` は残してください）。
- 旧版のモデルも評価の相手に入れるには、`--set eval_opponents='["rule", "imitation", "runs/v0/best.pt"]'` のようにします。

## 設定の一覧

`selfplay/train.py` の `DEFAULTS` に、すべての設定と説明があります。設定ファイル（JSON）で上書きし、さらに `--set 名前=値` で1つずつ上書きできます。

## モデルを差し替える

`policy_module` に、`features(obs)`・`load(path, device)`・`save(path, model, step, extra)` を持つモジュールを指定すると、別の形のモデルでも自己対戦できます（初期値は `training.model`）。
局面の見込みを出す価値のネットは別に持つので、手を選ぶモデルの中身には手を入れません。

## 速くする設定（既定では使わない）

設定の `batched_opponents` と `cuda_graphs` で、自己対戦の推論を速くできます（`selfplay/stacked.py`）。どちらも既定は `false` で、使わなければ今までと同じ結果になります。

- `batched_opponents=true`: 牌譜モデルの相手と過去の自分を、版が違っても1回の計算にまとめます。今は版ごとに別々に GPU を呼ぶので、過去の自分が増えるほど遅くなります（本番の 560回目で、1回の対局の約7割がこの呼び出しでした）。相手（版の選び方）と、その手の確率は変わりません。変わるのは確率で手を選ぶときの乱数の引き方と、小数の丸めのわずかな違いだけです。`training.model.PolicyNet` の形のモデルだけで使えます。
- `cuda_graphs=true`（GPU のときだけ）: 学習する自分と、まとめた相手の前向きの計算を、判断の数ごとに CUDA グラフに記録して再生します。出力は変わりません。記録に失敗したら、注意を出してそのまま計算します。CPU では使いません。
  走り出しに、判断の数の大きい順に全部を記録します（学習する自分は1〜64、まとめた相手は1〜16）。こうすると記録のメモリの置き場がいちばん大きい記録1つ分で止まり、長く回しても育ちません。評価のあとと更新の前には、取っておいたメモリを返します。どちらかの設定を使うときは、1回の記録に GPU のメモリ（`gpu_mem_mib`）が入ります。

```
python -m selfplay.train --config selfplay/configs/holojan_rtx4060.json --init runs/hj-imit/best.pt --out runs/hj-sp2 `
    --set batched_opponents=true --set cuda_graphs=true
```

試験は `python tests/test_stacked.py`（GPU があれば CUDA グラフの試験も回ります）。
回している実行の途中で切り替えると、同じ実行の中で乱数の引き方が変わるので、比べに使う実行では切り替えないでください。
