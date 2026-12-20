"""data ワークフローの compare_aux の結果を、表にまとめる（GitHub の Summary に出す Markdown）。

  python tools/compare_report.py <フォルダ> [1つ目 2つ目]     初期値は base aux
  python tools/compare_report.py --flags <版>                その版の学習に付ける training.train の引数

版: base（予測なし）、aux（順位と収支を予測、収支は回帰）、aux-hlgauss（収支を HL-Gauss で）

フォルダの中身（無いものは飛ばします）:
  runs/<版>/log.jsonl                           学習の記録（確認用データの正解率など）
  runs/<版>/eval-rule.json                      ルールの相手との対局
  runs/<版>/eval-ref.json                       旧版のモデルとの対局
  <2つ目>-vs-<1つ目>.json, <1つ目>-vs-<2つ目>.json   2つを直接打たせた対局（前の名前が1人の側）
"""

import json
import math
import sys
from pathlib import Path

NAMES = {"base": "予測なし（base）", "aux": "順位と収支を予測・収支は回帰（aux）",
         "aux-hlgauss": "順位と収支を予測・収支は HL-Gauss（aux-hlgauss）"}
FLAGS = {"base": "", "aux": "--aux", "aux-hlgauss": "--aux --aux-loss hlgauss"}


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


def report(folder, first="base", second="aux"):
    folder = Path(folder)
    lines = [f"## {NAMES[first]} と {NAMES[second]} の比較", "",
             "| | 正解率（確認用） | 順位の正解率 | 収支の平均誤差 | ルール相手の平均順位 | 旧版相手の平均順位 |",
             "|---|---|---|---|---|---|"]
    for v in (first, second):
        rec = best_record(folder / "runs" / v / "log.jsonl")
        acc = f"{rec['valid_acc']:.4f}（{rec['valid_n']}場面、{rec['step']}歩）" if rec else "―"
        racc = f"{rec['valid_rank_acc']:.3f}" if rec and "valid_rank_acc" in rec else "―"
        mae = f"{rec['valid_delta_mae']:.0f}点" if rec and "valid_delta_mae" in rec else "―"
        lines.append(f"| {NAMES[v]} | {acc} | {racc} | {mae} | "
                     f"{rank_cell(read_json(folder / 'runs' / v / 'eval-rule.json'))} | "
                     f"{rank_cell(read_json(folder / 'runs' / v / 'eval-ref.json'))} |")
    a = read_json(folder / f"{second}-vs-{first}.json")
    b = read_json(folder / f"{first}-vs-{second}.json")
    lines += ["", "平均順位は小さいほど強く、2.50 なら相手と互角です。± は標準誤差です。", ""]
    if a:
        lines.append(f"- {second} 1人 対 {first} 3人: {second} の平均順位 {rank_cell(a)}")
    if b:
        lines.append(f"- {first} 1人 対 {second} 3人: {first} の平均順位 {rank_cell(b)}")
    if a and b:
        # second が強ければ a は 2.5 より小さく、b は 2.5 より大きい。2つを合わせた差（正なら second が強い）
        diff = (b["mean_rank"] - a["mean_rank"]) / 2
        se = math.sqrt(a["mean_rank_se"] ** 2 + b["mean_rank_se"] ** 2) / 2
        verdict = (f"{second} のほうが強い" if diff > 2 * se else f"{first} のほうが強い" if diff < -2 * se
                   else "はっきりした差はない（標準誤差の2倍以内）")
        lines.append(f"- 直接対決を合わせた差: {diff:+.3f} ± {se:.3f} 順位（正なら {second} が強い）→ {verdict}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "--flags":
        if args[1] not in FLAGS:
            sys.exit(f"版は {', '.join(FLAGS)} のどれかです")
        print(FLAGS[args[1]])
    elif len(args) in (1, 3) and all(v in NAMES for v in args[1:]):
        print(report(*args))
    else:
        sys.exit(__doc__)
