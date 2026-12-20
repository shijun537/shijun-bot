"""data ワークフローの compare_aux の結果を、表にまとめる（GitHub の Summary に出す Markdown）。

  python tools/compare_report.py <フォルダ>

フォルダの中身（無いものは飛ばします）:
  runs/base/log.jsonl, runs/aux/log.jsonl      学習の記録（確認用データの正解率など）
  runs/<版>/eval-rule.json                      ルールの相手との対局
  runs/<版>/eval-ref.json                       旧版のモデルとの対局
  aux-vs-base.json, base-vs-aux.json            足した後と前を直接打たせた対局
"""

import json
import math
import sys
from pathlib import Path

NAMES = {"base": "足す前（base）", "aux": "足した後（aux）"}


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def best_record(log_path):
    """確認用データの正解率がいちばん高かった記録。"""
    if not log_path.exists():
        return None
    recs = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    recs = [r for r in recs if "valid_acc" in r]
    return max(recs, key=lambda r: r["valid_acc"]) if recs else None


def rank_cell(ev):
    if not ev:
        return "―"
    return f"{ev['mean_rank']:.3f} ± {ev['mean_rank_se']:.3f}（{ev['games']}局）"


def report(folder):
    folder = Path(folder)
    lines = ["## 順位と収支の予測を足す前と後", "",
             "| | 正解率（確認用） | 順位の正解率 | 収支の平均誤差 | ルール相手の平均順位 | 旧版相手の平均順位 |",
             "|---|---|---|---|---|---|"]
    for v in ("base", "aux"):
        rec = best_record(folder / "runs" / v / "log.jsonl")
        acc = f"{rec['valid_acc']:.4f}（{rec['valid_n']}場面、{rec['step']}歩）" if rec else "―"
        racc = f"{rec['valid_rank_acc']:.3f}" if rec and "valid_rank_acc" in rec else "―"
        mae = f"{rec['valid_delta_mae']:.0f}点" if rec and "valid_delta_mae" in rec else "―"
        lines.append(f"| {NAMES[v]} | {acc} | {racc} | {mae} | "
                     f"{rank_cell(read_json(folder / 'runs' / v / 'eval-rule.json'))} | "
                     f"{rank_cell(read_json(folder / 'runs' / v / 'eval-ref.json'))} |")
    a, b = read_json(folder / "aux-vs-base.json"), read_json(folder / "base-vs-aux.json")
    lines += ["", "平均順位は小さいほど強く、2.50 なら相手と互角です。± は標準誤差です。", ""]
    if a:
        lines.append(f"- 足した後1人 対 足す前3人: 足した後の平均順位 {rank_cell(a)}")
    if b:
        lines.append(f"- 足す前1人 対 足した後3人: 足す前の平均順位 {rank_cell(b)}")
    if a and b:
        # 足した後が強ければ a は 2.5 より小さく、b は 2.5 より大きい。2つを合わせた差（正なら足した後が強い）
        diff = (b["mean_rank"] - a["mean_rank"]) / 2
        se = math.sqrt(a["mean_rank_se"] ** 2 + b["mean_rank_se"] ** 2) / 2
        verdict = ("足した後のほうが強い" if diff > 2 * se else "足す前のほうが強い" if diff < -2 * se
                   else "はっきりした差はない（標準誤差の2倍以内）")
        lines.append(f"- 直接対決を合わせた差: {diff:+.3f} ± {se:.3f} 順位（正なら足した後が強い）→ {verdict}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(report(sys.argv[1]))
