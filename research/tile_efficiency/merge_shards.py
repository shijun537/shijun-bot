"""analyze.py --shard i/n で分けて調べた結果を1つにまとめる。

  python -m research.tile_efficiency.merge_shards --out out/tile_efficiency out/shard0 out/shard1 ...

まとめた後は、分けずに調べたときと同じように report.py・meta.py・win_rules.py が使えます。
場面の記録は (対局, 席, 局, 巡目) の順に並べ直します（分けずに調べたときも、書き出す順は決まっていないため）。
bots.json はどの分け方でも同じはずなので、違えば止めます。
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def _read(path):
    return [json.loads(x) for x in gzip.open(path, "rt", encoding="utf-8")]


def _write(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def merge(shards, out):
    out.mkdir(parents=True, exist_ok=True)
    bots = [json.loads((s / "bots.json").read_text(encoding="utf-8")) for s in shards]
    if any(b != bots[0] for b in bots[1:]):
        raise SystemExit("bots.json が分けた結果どうしで違います（ZIP や引数がそろっていない）")
    (out / "bots.json").write_text(json.dumps(bots[0], ensure_ascii=False, indent=1), encoding="utf-8")
    decisions = sorted((r for s in shards for r in _read(s / "decisions.jsonl.gz")),
                       key=lambda r: (r["g"], r["seat"], r["ky"], r["turn"]))
    kyoku = sorted((r for s in shards for r in _read(s / "kyoku.jsonl.gz")), key=lambda r: r["g"])
    if len({r["g"] for r in kyoku}) != len(kyoku):
        raise SystemExit("同じ対局が2つ以上の分け方に入っています（--shard の指定が重なっている）")
    _write(out / "decisions.jsonl.gz", decisions)
    _write(out / "kyoku.jsonl.gz", kyoku)
    runs = [json.loads((s / "run.json").read_text(encoding="utf-8")) for s in shards]
    summary = {"games_total": runs[0]["games_total"], "games_analyzed": sum(r["games_analyzed"] for r in runs),
               "decisions": len(decisions), "n_errors": sum(r["n_errors"] for r in runs),
               "errors": [e for r in runs for e in r["errors"]][:20],
               "stopped_by_time": any(r["stopped_by_time"] for r in runs),
               "seconds": max(r["seconds"] for r in runs), "seconds_total": sum(r["seconds"] for r in runs),
               "shards": len(runs), "workers": runs[0]["workers"], "zips": runs[0]["zips"],
               "params": {k: v for k, v in runs[0]["params"].items() if k != "shard"}}
    (out / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("shards", type=Path, nargs="+")
    args = ap.parse_args(argv)
    print(json.dumps(merge(args.shards, args.out), ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
