"""段0: PC の riichienv の encode_extended で、向聴数まわりのチャンネルがどこにあり、何の値かを確かめる。

牌譜の打牌の場面（手本の席に限らない）を集め、各チャンネルを inputs.py の候補の量と突き合わせる。
  - 一致の割合が --min-match 以上の候補を、そのチャンネルの量とする
  - 「3つの形の最小（_all）」と「通常の手だけ（_reg）」は、両者が違う場面だけで比べて見分ける
結果は channel_map.json（(b′) の入れ替えに使う）と、人が読む表（標準出力）。

  python research/chiitoitsu/probe_channels.py --positions runs/chiitoitsu/positions.jsonl.gz --n 3000 \
      --out runs/chiitoitsu/channel_map.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.inputs import candidates, quantities  # noqa: E402
from research.chiitoitsu.pc_common import discard_steps, find_obs  # noqa: E402


def load_positions(path, n):
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
            if len(out) >= n:
                break
    return out


def main(argv=None):
    import numpy as np
    from training.model import features
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=Path, required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--min-match", type=float, default=0.995)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    recs = load_positions(args.positions, args.n)
    by_file = defaultdict(list)
    for r in recs:
        by_file[r["file"]].append(r)
    xs, qs, differ = [], [], []
    missing = 0
    for f, rs in by_file.items():
        steps = discard_steps(f)
        for r in rs:
            hit = find_obs(steps, r)
            if hit is None:
                missing += 1
                continue
            x, _ = features(hit[0])
            q = quantities(r["hand"], r.get("visible"))
            xs.append(np.array(x, copy=True))
            qs.append(q)
            differ.append(q["scalar"]["sh14_all"] != q["scalar"]["sh14_reg"])
    print(f"場面 {len(xs)} 件（引き当てられなかった {missing} 件）。通常の手と最小の向聴数が違う場面 {sum(differ)} 件")
    X = np.stack(xs)                      # (n, 215, 34)
    differ = np.array(differ)
    names = [nm for nm, _ in candidates(qs[0])]
    C = np.array([[v for _, v in candidates(q)] for q in qs], dtype=np.float32)   # (n, 候補, 34)
    channels, near = [], []
    for ch in range(X.shape[1]):
        xc = X[:, ch, :]
        if np.all(xc == xc[:1]):          # どの場面でも同じ値のチャンネルは量ではない
            continue
        hit = np.all(np.abs(C - xc[:, None, :]) < 1e-4, axis=2)     # (n, 候補)
        rate = hit.mean(0)
        rate_d = hit[differ].mean(0) if differ.any() else np.full(len(names), np.nan)
        j = int(np.argmax(rate + np.nan_to_num(rate_d) * 1e-3))
        near.append({"ch": ch, "best": names[j], "match": round(float(rate[j]), 4),
                     "match_when_forms_differ": None if np.isnan(rate_d[j]) else round(float(rate_d[j]), 4),
                     "differs_when_forms_differ": bool(differ.any() and not np.allclose(
                         xc[differ].mean(0), xc[~differ].mean(0), atol=1e-3)) if (~differ).any() else None})
        if rate[j] < args.min_match:
            continue
        row = {"ch": ch, "quantity": names[j], "match": round(float(rate[j]), 5),
               "match_when_forms_differ": None if np.isnan(rate_d[j]) else round(float(rate_d[j]), 5)}
        if "_all" in names[j]:
            k = names.index(names[j].replace("_all", "_reg"))
            row["reg_match_when_forms_differ"] = None if np.isnan(rate_d[k]) else round(float(rate_d[k]), 5)
        channels.append(row)
    for row in channels:
        print(row)
    print("一致しなかったチャンネル（値が場面で変わるもの。いちばん近い候補と一致の割合）:")
    for row in near:
        if row["match"] < args.min_match:
            print(" ", row)
    ok = [r for r in channels if "_all" in r["quantity"] and (r["match_when_forms_differ"] or 0) >= args.min_match]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"positions": len(xs), "forms_differ": int(differ.sum()),
                                    "channels": ok, "all_matched": channels,
                                    "unmatched": [r for r in near if r["match"] < args.min_match]}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"(b′) で入れ替えるチャンネル {len(ok)} 個を {args.out} に書きました。")
    if not ok:
        print("向聴数の最小の値に当たるチャンネルが見つかりませんでした。段2 に進まず、結果を報告してください。")


if __name__ == "__main__":
    main()
