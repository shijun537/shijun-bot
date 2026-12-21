"""牌効率が「メタ」で淘汰されているかを、2つの観点で確かめる（analyze.py の出力を使う）。

  python -m research.tile_efficiency.meta --out out/tile_efficiency

観点1 強さとの関係: ボットごとに「立直のない場面で受け入れ最大を切った割合」を出し、平均順位と比べる。
  向聴数の違いで一致率が変わるので、向聴数ごとの全体の割合を引いた「上乗せ」で比べる。
  平均順位は調べた対局を含むもの（その対局の運が入る）と、別の日か調べなかった対局だけのもの（入らない）の両方で見る。
観点2 読まれているか: 立直までの打牌が牌効率どおりだった立直ほど、ロン和了が少ないか。
  待ちの枚数が同じくらいの立直どうしで比べ、ツモ和了（読みに関係しない）も並べる。

書き出すもの: meta.json と meta.md
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sh_bucket(s):
    return min(s, 3)


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else 0.0


def boot_ci(items, stat, reps=2000, seed=0):
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        sample = [items[rng.randrange(len(items))] for _ in items]
        try:
            vals.append(stat(sample))
        except ZeroDivisionError:
            continue
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def load(out):
    base_n, base_y = defaultdict(int), defaultdict(int)
    recs = []
    for line in gzip.open(out / "decisions.jsonl.gz", "rt", encoding="utf-8"):
        r = json.loads(line)
        recs.append((r["g"], r["ky"], r["seat"], r["name"], r["turn"], r["others_riichi"], r["sh_before"],
                     r["is_best"], r["riichi_decl"], r["uk"]))
        if r["others_riichi"] == 0:
            b = sh_bucket(r["sh_before"])
            base_n[b] += 1
            base_y[b] += r["is_best"]
    base = {b: base_y[b] / base_n[b] for b in base_n}
    return recs, base


def view1(recs, base, bots, min_dec, min_games):
    per = defaultdict(lambda: [0, 0, 0.0])  # 名前 → [場面数, 一致数, 上乗せの合計]
    for g, ky, seat, name, turn, oth, sh, best, decl, uk in recs:
        if oth == 0 and name:
            p = per[name]
            p[0] += 1
            p[1] += best
            p[2] += best - base[sh_bucket(sh)]
    info = {b["name"]: b for b in bots}
    rows = []
    for name, (n, y, ex) in sorted(per.items()):  # 名前の順（読んだ順によらず同じ結果にする）
        b = info.get(name)
        if not b or n < min_dec or b["games"] < min_games:
            continue
        rows.append({"name": name, "n": n, "agree": y / n, "excess": ex / n, "rank_same": b["avg_rank"],
                     "rank_other": b.get("other_day_avg_rank") if b.get("other_day_games", 0) >= min_games else None,
                     "tier": b.get("tier")})
    res = {"bots": len(rows)}
    for key in ("rank_same", "rank_other"):
        rs = [r for r in rows if r[key] is not None]
        if len(rs) < 10:
            continue
        rho = spearman([r["excess"] for r in rs], [r[key] for r in rs])
        lo, hi = boot_ci(rs, lambda s: spearman([r["excess"] for r in s], [r[key] for r in s]))
        res[key] = {"bots": len(rs), "rho": rho, "lo": lo, "hi": hi}
    # 別の日の平均順位で5つに分けた表（強い順）
    rs = sorted([r for r in rows if r["rank_other"] is not None], key=lambda r: r["rank_other"])
    groups = []
    for i in range(5):
        part = rs[i * len(rs) // 5:(i + 1) * len(rs) // 5]
        if part:
            n = sum(r["n"] for r in part)
            groups.append({"group": i + 1, "bots": len(part),
                           "rank_other": sum(r["rank_other"] for r in part) / len(part),
                           "agree": sum(r["agree"] * r["n"] for r in part) / n,
                           "excess": sum(r["excess"] * r["n"] for r in part) / n})
    res["quintiles"] = groups
    res["rows"] = rows
    return res


def view2(recs, kyoku_path, min_pre):
    # 立直までの打牌（他家の立直のない場面）の一致率と、宣言牌を切った後の待ちの枚数
    pre = defaultdict(lambda: [0, 0])
    wait = {}
    for g, ky, seat, name, turn, oth, sh, best, decl, uk in recs:
        if decl:
            wait[(g, ky, seat)] = (turn, uk)
    for g, ky, seat, name, turn, oth, sh, best, decl, uk in recs:
        w = wait.get((g, ky, seat))
        if w and turn <= w[0] and oth == 0:
            p = pre[(g, ky, seat)]
            p[0] += 1
            p[1] += best
    items = []
    for line in gzip.open(kyoku_path, "rt", encoding="utf-8"):
        k = json.loads(line)
        for kd in k["kyoku"]:
            for s, _turn in kd["riichi"].items():
                key = (k["g"], kd["ky"], int(s))
                if key not in wait or pre[key][0] < min_pre:
                    continue
                wins = [h for h in kd["hora"] if h[0] == int(s)]
                ron = any(h[1] != int(s) for h in wins)
                tsumo = any(h[1] == int(s) for h in wins)
                items.append({"g": k["g"], "agree": pre[key][1] / pre[key][0], "wait": wait[key][1],
                              "ron": ron, "tsumo": tsumo})
    if not items:
        return {"riichi": 0}
    med = sorted(i["agree"] for i in items)[len(items) // 2]
    for i in items:
        i["high"] = i["agree"] >= med
        i["wb"] = "1-3枚" if i["wait"] <= 3 else "4-6枚" if i["wait"] <= 6 else "7枚以上"

    def diff(sample, key):
        """待ちの枚数の区分ごとに（一致率が高い立直 − 低い立直）の差を出し、件数で重みをつけて平均する。"""
        cells = defaultdict(lambda: [[0, 0], [0, 0]])
        for i in sample:
            c = cells[i["wb"]][i["high"]]
            c[0] += 1
            c[1] += i[key]
        tot = w = 0.0
        for hi_lo in cells.values():
            (nl, yl), (nh, yh) = hi_lo
            if nl and nh:
                weight = nl + nh
                tot += weight * (yh / nh - yl / nl)
                w += weight
        return tot / w

    by_game = defaultdict(list)
    for i in items:
        by_game[i["g"]].append(i)
    games = list(by_game.values())

    def game_boot(key):
        rng = random.Random(1)
        vals = []
        for _ in range(1000):
            s = [x for _ in games for x in games[rng.randrange(len(games))]]
            try:
                vals.append(diff(s, key))
            except ZeroDivisionError:
                pass
        vals.sort()
        return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]

    table = []
    for wb in ("1-3枚", "4-6枚", "7枚以上"):
        for high in (True, False):
            part = [i for i in items if i["wb"] == wb and i["high"] == high]
            if part:
                table.append({"wait": wb, "agree": "高い" if high else "低い", "n": len(part),
                              "ron": sum(i["ron"] for i in part) / len(part),
                              "tsumo": sum(i["tsumo"] for i in part) / len(part)})
    out = {"riichi": len(items), "median_agree": med, "table": table}
    for key in ("ron", "tsumo"):
        try:  # 待ちの枚数の区分のどれにも「高い」と「低い」がそろわないと比べられない（対局が少ないとき）
            d = diff(items, key)
            lo, hi = game_boot(key)
        except (ZeroDivisionError, IndexError):
            continue
        out[f"diff_{key}"] = {"d": d, "lo": lo, "hi": hi}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "tile_efficiency")
    ap.add_argument("--min-decisions", type=int, default=300, help="観点1で使うボットの最少場面数")
    ap.add_argument("--min-pre", type=int, default=4, help="観点2で使う立直の、立直までの最少打牌数")
    args = ap.parse_args(argv)
    bots_info = json.loads((args.out / "bots.json").read_text(encoding="utf-8"))
    recs, base = load(args.out)
    v1 = view1(recs, base, bots_info["bots"], args.min_decisions, bots_info["min_games"])
    v2 = view2(recs, args.out / "kyoku.jsonl.gz", args.min_pre)
    (args.out / "meta.json").write_text(json.dumps({"base": base, "view1": v1, "view2": v2}, ensure_ascii=False,
                                                   indent=1), encoding="utf-8")

    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    L = ["## 観点1: 牌効率どおりの割合と強さ（ボットごと）", "",
         f"立直のない場面の向聴数ごとの一致率（全体）: " + "、".join(f"{k}向聴{'以上' if k == 3 else ''} {pct(v)}"
                                                     for k, v in sorted(base.items())), "",
         f"{args.min_decisions}場面以上あるボット {v1['bots']} 体。順位相関（上乗せ と 平均順位。正なら「牌効率どおりのボットほど順位が悪い」）:", ""]
    for key, label in (("rank_same", "調べた対局を含む平均順位（調べた対局の運が入る）"), ("rank_other", "別の日か、調べなかった対局だけの平均順位（運が入らない）")):
        if key in v1:
            r = v1[key]
            L.append(f"- {label}: ρ = {r['rho']:+.2f}（95%区間 {r['lo']:+.2f}〜{r['hi']:+.2f}、{r['bots']}体）")
    L += ["", "| 運が入らない平均順位で5分割（1が強い） | ボット数 | 平均順位 | 一致率 | 上乗せ |", "|---|---:|---:|---:|---:|"]
    for q in v1["quintiles"]:
        L.append(f"| {q['group']} | {q['bots']} | {q['rank_other']:.3f} | {pct(q['agree'])} | {100 * q['excess']:+.1f} |")
    L += ["", "## 観点2: 牌効率どおりの立直は読まれているか", ""]
    if v2.get("riichi"):
        L.append(f"立直 {v2['riichi']} 件。立直までの一致率の中央値 {pct(v2['median_agree'])} で「高い」「低い」に分けた。")
        L += ["", "| 待ちの枚数 | 立直までの一致率 | 件数 | ロン和了 | ツモ和了 |", "|---|---|---:|---:|---:|"]
        for t in v2["table"]:
            L.append(f"| {t['wait']} | {t['agree']} | {t['n']} | {pct(t['ron'])} | {pct(t['tsumo'])} |")
        for key, label in (("ron", "ロン和了"), ("tsumo", "ツモ和了")):
            d = v2.get(f"diff_{key}")
            if d is None:
                L.append(f"- {label}の差: 比べられる組がありません（対局が少ないため）")
                continue
            L.append(f"- {label}の差（高い − 低い、待ちの枚数をそろえた平均）: {100 * d['d']:+.1f} ポイント"
                     f"（95%区間 {100 * d['lo']:+.1f}〜{100 * d['hi']:+.1f}）")
    (args.out / "meta.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
