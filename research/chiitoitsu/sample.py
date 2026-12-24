"""positions.py の場面から、測りに使う組を決まった乱数で選ぶ（標準ライブラリだけ）。

  lean  （計画 13.2・13.3）対子4組以上で、七対子の向聴数 < 通常の手（sub "<"、最大 4,000）と = （sub "="、最大 1,000）
  curve （chiitoitsu-decisions 4.2(1)）対子 2・3・4・5 組（6組は参考）で、2つの道の最善が違う場面、各最大 1,000

  python research/chiitoitsu/sample.py --positions runs/chiitoitsu/positions.jsonl.gz --out runs/chiitoitsu/sample.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

LIMITS = {("lean", "<"): 4000, ("lean", "="): 1000}
CURVE_PAIRS = (2, 3, 4, 5, 6)
CURVE_LIMIT = 1000


def rec_id(r):
    return f"{r['g']}:{r['ky']}:{r['seat']}:{r['dahai_n']}"


def groups_of(r):
    out = []
    if r["pairs"] >= 4 and r["cmp"] in ("<", "="):
        out.append(("lean", r["cmp"]))
    if r["pairs"] in CURVE_PAIRS and r["side"] is not None:
        out.append(("curve", str(r["pairs"])))
    return out


def choose(recs, seed=0):
    """組ごとに決まった乱数で選ぶ。同じ場面が2つの組に入ることはある（測る物が違うため）。"""
    buckets = {}
    for r in recs:
        for key in groups_of(r):
            buckets.setdefault(key, []).append(r)
    chosen = []
    for key in sorted(buckets):
        rs = sorted(buckets[key], key=rec_id)
        random.Random(f"{seed}:{key}").shuffle(rs)
        lim = LIMITS.get(key, CURVE_LIMIT)
        for r in rs[:lim]:
            chosen.append({**r, "id": rec_id(r), "set": key[0], "sub": key[1]})
    return chosen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    with gzip.open(args.positions, "rt", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    chosen = choose(recs, args.seed)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for r in chosen:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    count = {}
    for r in chosen:
        count[(r["set"], r["sub"])] = count.get((r["set"], r["sub"]), 0) + 1
    print(f"{len(chosen)} 件を {args.out} に書きました:", {f"{a}/{b}": n for (a, b), n in sorted(count.items())})


if __name__ == "__main__":
    main()
