# PC で小さく試す命令（ホロじゃんの学習の準備、PR #19）

場所: G:\AI\Gemini\shijun-oshijong-ai（PowerShell）。
順番: PC の担当にいま入っている予定（牌効率の測り直し → #12 の速度測定 → ラス回避の数え直し → 2,000局の試し）の**あと**に置く。手順 4 と 5b は GPU と CPU をたくさん使うので、ほかの重い実行と重ねない。
所要時間は 4060 で測っていない見込み（#12 の測定で速さが分かれば直す）。

## 0. Rust と C++ ビルドツールを入れる（Shijun さんの了承済み 12/21 10:33。10〜40分）
入っているかを先に見る。両方出れば 0 は飛ばす。
```
cargo --version
& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
```
（1行目で版、2行目でフォルダの場所が出れば、両方入っている）
無いものだけ入れる（winget が無ければ https://rustup.rs の rustup-init.exe を手で実行）:
```
winget install --id Rustlang.Rustup -e
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```
PowerShell を開き直して `cargo --version` で版が出ることを確かめる。ビルドツールは数GB。

## 1. ブランチを取る（1分）
```
git fetch origin
git switch -c holojan-training origin/holojan-training
```
（#19 がマージ済みなら `git switch main; git pull` でよい）

## 2. ホロじゃん用の仮想環境（初回のみ、10〜30分。CPU を使う）
```
$env:PYTHONUTF8 = "1"
py -3.12 -m venv .venv-holojan
.venv-holojan\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pytorch.org の Get Started に出る CUDA 版の命令に合わせる
pip install -r requirements-train.txt
python tools/build_riichienv_kiriage.py
python -c "import torch; print(torch.cuda.is_available())"
```
最後に「切り上げ満貫: OK（30符4翻のロンは子 8000点・親 12000点）」と True が出ること。`pip show riichienv` の版が `0.4.12+kiriage` になっていること。

## 3. 試験と牌譜の再生の確認（5〜10分、CPU）
```
$env:PYTHONUTF8 = "1"
python tests/test_reward.py
python tests/test_holojan.py --require-kiriage
python tests/test_selfplay.py
python tools/build_dataset.py --check 200
```
「再生できなかった局」が出たら、その行を報告（牌譜モデルは公式の riichienv 0.4.12 の別環境で作ることになる）。

## 4. 牌譜モデルを短く作る（見込み 30分〜1時間、GPU と CPU をたくさん使う）
```
python -m training.train --data data/riichilab/games4p --out runs/hj-imit-try --preset gpu --device cuda `
    --steps 20000 --batch 1024 --workers 6 --eval-every 2000 --aux
python -m training.evaluate --candidate runs/hj-imit-try/best.pt --opponent rule --games 200
```
報告してほしいもの: runs/hj-imit-try/log.jsonl の最後の2行、evaluate の平均順位、かかった時間。
※ hj-imit-try は手本を top2 で作る試しで、Miai と pxr の席も入ります。仕組みの確認だけに使い、どの学習の出発点にもしません（本番は docs/HOLOJAN_TRAINING.md の手順 2、`--learn-from ucb`）。

## 5. 変更の前と後を同じ条件で比べる

### 5a. 既定の設定が変わっていないこと（CPU、5〜15分×2）
```
git worktree add ..\sj-main origin/main
python -m selfplay.train --config selfplay/configs/tiny_cpu.json --init runs/hj-imit-try/best.pt --out runs/cmp-after
cd ..\sj-main
python -m selfplay.train --config selfplay/configs/tiny_cpu.json --init ..\shijun-oshijong-ai\runs\hj-imit-try\best.pt --out ..\shijun-oshijong-ai\runs\cmp-before
cd ..\shijun-oshijong-ai
git worktree remove ..\sj-main
```
報告してほしいもの: runs/cmp-before/log.jsonl と runs/cmp-after/log.jsonl の中身（self_mean_rank_in_pool と評価の mean_rank が一致するはず）。

### 5b. 順位の報酬と順位点の報酬（ウマ 5-15・25000点返しは設定に入っている。GPU、見込み 1〜3時間×2）
同じ牌譜モデル・同じ設定・同じ種で、報酬だけ変える。
```
python -m selfplay.train --config selfplay/configs/holojan_rtx4060.json --init runs/hj-imit-try/best.pt --out runs/cmp-rank `
    --set iterations=20 --set reward_mode=rank
python -m selfplay.train --config selfplay/configs/holojan_rtx4060.json --init runs/hj-imit-try/best.pt --out runs/cmp-uma `
    --set iterations=20
```
報告してほしいもの: 両方の log.jsonl の type=eval の行（mean_rank・mean_points）、games_per_hour、かかった時間。
※ rank のほうは順位点を記録しないので、比べるのは平均順位。順位点は uma 側だけ。

## 6. 本番（Shijun さんの了承のあと）
docs/HOLOJAN_TRAINING.md の手順 2（牌譜モデル 200000 歩）と手順 4。
