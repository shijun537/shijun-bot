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


def match_channels(X, qs, differ, min_match=0.995, min_cases=30):
    """X: (n, 215, 34)、qs: 場面ごとの quantities()、differ: 向聴数が形で違う場面の印。

    返り値: (入れ替えるチャンネル, 一致した全部, 一致しなかったチャンネル)
    """
    import numpy as np
    names = [nm for nm, _ in candidates(qs[0])]
    C = np.array([[v for _, v in candidates(q)] for q in qs], dtype=np.float32)   # (n, 候補, 34)
    # 候補ごとの「形で値が変わる場面」: _all の量は、同じ量の _reg と値が違う場面。ほかの量は向聴数が違う場面
    D = np.zeros((len(names), len(qs)), dtype=bool)
    for j, nm in enumerate(names):
        if "_all" in nm and nm.replace("_all", "_reg") in names:
            k = names.index(nm.replace("_all", "_reg"))
            D[j] = np.any(np.abs(C[:, j, :] - C[:, k, :]) > 1e-6, axis=1)
        else:
            D[j] = differ
    print("候補ごとの、形で値が変わる場面の数（例）:",
          {nm: int(D[j].sum()) for j, nm in enumerate(names) if nm.startswith(("sh14_all/8", "uk_best_all", "kinds_best_all/34"))
           and nm.endswith(("/8", "/80", "/34"))})
    for ch in (80,):
        if ch < X.shape[1]:
            xc = X[:, ch, :]
            rows = []
            for j, nm in enumerate(names):
                if nm.startswith("uk_best_all") and nm.endswith("/80"):
                    hit = np.all(np.abs(C[:, j, :] - xc) < 1e-4, axis=1)
                    rows.append((nm, round(float(hit.mean()), 4), round(float(hit[D[j]].mean()), 4) if D[j].any() else None))
            print(f"ch{ch} と受け入れの候補（全体の一致, 形で値が変わる場面の一致）:", rows)
    channels, near = [], []
    for ch in range(X.shape[1]):
        xc = X[:, ch, :]
        if np.all(xc == xc[:1]):          # どの場面でも同じ値のチャンネルは量ではない
            continue
        hit = np.all(np.abs(C - xc[:, None, :]) < 1e-4, axis=2)     # (n, 候補)
        rate = hit.mean(0)
        rate_d = np.array([hit[D[j], j].mean() if D[j].any() else np.nan for j in range(len(names))])
        # 形が違う場面での一致を先に見る（形に関係しない量どうしの取り違えを避ける）。並べば全体の一致で決める
        score = np.where(D.sum(1) >= min_cases, np.nan_to_num(rate_d), 0.0) + rate * 1e-3
        j = int(np.argmax(score))
        near.append({"ch": ch, "best": names[j], "match": round(float(rate[j]), 4),
                     "match_when_forms_differ": None if np.isnan(rate_d[j]) else round(float(rate_d[j]), 4),
                     "differs_when_forms_differ": bool(differ.any() and not np.allclose(
                         xc[differ].mean(0), xc[~differ].mean(0), atol=1e-3)) if (~differ).any() else None})
        if rate[j] < min_match:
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
        if row["match"] < min_match:
            print(" ", row)
    # 入れ替えるチャンネル: 「3つの形の最小」の量で、形が違う場面で min_match 以上合うもの。
    # 全体でも合えば値をそのまま入れ替え（replace）、全体では合わなければ形の差だけを足す（delta）。
    for r in near:
        if (r["match"] < min_match and "_all" in r["best"]
                and (r["match_when_forms_differ"] or 0) >= min_match):
            channels.append({"ch": r["ch"], "quantity": r["best"], "match": r["match"],
                             "match_when_forms_differ": r["match_when_forms_differ"]})
    for r in channels:
        r["mode"] = "replace" if r["match"] >= min_match else "delta"
    ok = [r for r in channels if "_all" in r["quantity"] and (r["match_when_forms_differ"] or 0) >= min_match]
    return ok, channels, near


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
            q = quantities(r["hand"], r.get("visible"), r.get("dora"))
            xs.append(np.array(x, copy=True))
            qs.append(q)
            differ.append(q["scalar"]["sh14_all"] != q["scalar"]["sh14_reg"])
    print(f"場面 {len(xs)} 件（引き当てられなかった {missing} 件）。通常の手と最小の向聴数が違う場面 {sum(differ)} 件")
    X = np.stack(xs)                      # (n, 215, 34)
    differ = np.array(differ)
    ok, channels, near = match_channels(X, qs, differ, args.min_match)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"positions": len(xs), "forms_differ": int(differ.sum()),
                                    "channels": ok, "all_matched": channels,
                                    "unmatched": [r for r in near if r["match"] < args.min_match]}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"(b′) で入れ替えるチャンネル {len(ok)} 個を {args.out} に書きました:")
    for r in ok:
        print(f"  ch{r['ch']} {r['quantity']}（{r['mode']}、全体の一致 {r['match']}、形が違う場面 {r['match_when_forms_differ']}）")
    if not ok:
        print("向聴数の最小の値に当たるチャンネルが見つかりませんでした。段2 に進まず、結果を報告してください。")


if __name__ == "__main__":
    main()
