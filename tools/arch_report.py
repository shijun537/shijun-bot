"""モデルの型（今の畳み込み conv と pxr 型）の比べた結果を、Markdown の表にまとめる。

  python tools/arch_report.py --runs runs --evals evals --out report.md       学習のログと対局の結果から表を作る
  python tools/arch_report.py --speed                                          CPU での速さだけを測る

arch-compare ワークフローが最後に使います。手元でも同じフォルダの形なら使えます:
  runs/<型>/log.jsonl         training.train のログ（<型> は conv か pxr）
  evals/<名前>.json           training.evaluate --out の結果（名前は「候補-vs-相手」）
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NAMES = {"conv": "今の型（畳み込み）", "pxr": "pxr 型", "rule": "ルールの相手", "ref": "v1（今の自前モデル）"}


def speed(preset="small", batch=256, repeats=5):
    """CPU で、学習1歩（batch 件）と、1場面の判断にかかる時間を測る。入力はでたらめな数（速さだけを見る）。"""
    import torch
    import torch.nn.functional as F

    from training.model import PRESETS, PolicyNet
    from training.model_pxr import CELL_F, CELL_KIND, CELLS, IN_CHANNELS, PRESETS as PXR_PRESETS, PXR_ROWS, PxrNet

    torch.manual_seed(0)
    out = {}
    for arch, model, rows in (("conv", PolicyNet(**PRESETS[preset]), IN_CHANNELS),
                              ("pxr", PxrNet(**PXR_PRESETS[preset]), PXR_ROWS)):
        x = torch.rand(batch, rows, 34)
        if rows > IN_CHANNELS:              # 河のセルの表は、本物らしい整数を入れる
            cells = torch.randint(0, 4, (batch, CELLS, CELL_F))
            cells[..., CELL_KIND] = torch.randint(-1, 34, (batch, CELLS))
            flat = torch.zeros(batch, (rows - IN_CHANNELS) * 34)
            flat[:, :CELLS * CELL_F] = cells.view(batch, -1).float()
            x[:, IN_CHANNELS:] = flat.view(batch, -1, 34)
        mask = torch.ones(batch, 82, dtype=torch.bool)
        y = torch.randint(0, 34, (batch,))
        opt = torch.optim.AdamW(model.parameters())
        for i in range(repeats + 1):
            if i == 1:
                t0 = time.perf_counter()
            loss = F.cross_entropy(model(x, mask), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        step = (time.perf_counter() - t0) / repeats
        model.eval()
        with torch.no_grad():
            for i in range(31):
                if i == 1:
                    t0 = time.perf_counter()
                model(x[:1], mask[:1])
        out[arch] = {"params": sum(p.numel() for p in model.parameters()), "train_step_sec": step,
                     "train_samples_per_sec": batch / step, "infer_ms": (time.perf_counter() - t0) / 30 * 1000}
    return out


def read_log(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def report(runs, evals, sp):
    lines = ["## モデルの型の比べ（同じ牌譜・同じ歩数・同じシード）", ""]
    logs = {a: read_log(runs / a / "log.jsonl") for a in ("conv", "pxr") if (runs / a / "log.jsonl").exists()}
    if logs:
        lines += ["### 確認用データの正解率（牌譜の手と同じ手を選んだ割合）", "",
                  "| 歩数 | " + " | ".join(NAMES[a] for a in logs) + " |", "|---|" + "---|" * len(logs)]
        steps = sorted({r["step"] for recs in logs.values() for r in recs})
        for s in steps:
            cells = []
            for a in logs:
                r = next((r for r in logs[a] if r["step"] == s), None)
                cells.append(f"{r['valid_acc']:.3f}（損失 {r['valid_loss']:.3f}）" if r else "")
            lines.append(f"| {s} | " + " | ".join(cells) + " |")
        lines += ["", "学習の速さ（この実行機、牌譜の読み込みも含む）: " + "、".join(
            f"{NAMES[a]} {logs[a][-1]['samples_per_sec']:.0f} 場面/秒" for a in logs), ""]
    results = sorted(evals.glob("*.json")) if evals and evals.exists() else []
    if results:
        lines += ["### 打ち比べ（候補1人 + 相手3人、天鳳ルール東南戦、同じ番号の対局は同じ配牌）", "",
                  "| 候補 | 相手 | 対局数 | 平均順位 ± 標準誤差 | 1位/2位/3位/4位 | 平均の持ち点 |", "|---|---|---|---|---|---|"]
        for p in results:
            r = json.loads(p.read_text())
            cand, _, opp = p.stem.partition("-vs-")
            dist = "/".join(str(r["rank_counts"][k]) for k in ("1", "2", "3", "4"))
            lines.append(f"| {NAMES.get(cand, cand)} | {NAMES.get(opp, opp)} | {r['games']} | "
                         f"{r['mean_rank']:.2f} ± {r['mean_rank_se']:.2f} | {dist} | {r['mean_score']:.0f} |")
        lines += ["", "平均順位は 2.50 で互角、小さいほど強い。± の2倍より差が小さいときは、はっきりした差とは言えません。", ""]
    if sp:
        lines += ["### CPU での速さ（でたらめな入力で測ったモデルだけの時間）", "",
                  "| 型 | パラメータ | 学習1歩（256件） | 1場面の判断 |", "|---|---|---|---|"]
        for a, s in sp.items():
            lines.append(f"| {NAMES[a]} | {s['params']:,} | {s['train_step_sec']:.2f} 秒 | {s['infer_ms']:.1f} ミリ秒 |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--evals", type=Path)
    ap.add_argument("--speed", action="store_true", help="CPU での速さも測る")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    sp = speed() if args.speed else None
    text = report(args.runs, args.evals, sp)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
