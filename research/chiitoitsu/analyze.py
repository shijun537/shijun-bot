"""段2・3 の集計と判定（numpy だけ。riichienv も torch も要りません）。判定の線は holojan/results.md に先に書いたもの。

  確かめ1（13.2）: lean "<" の場面で、(a) と (b′) の七対子寄りの割合（argmax）と確率の合計。対の差を半荘ごとのブートストラップで
  確かめ2（13.3）: 同じ場面で、手本・e8-imit・it_01000 の七対子寄りの割合（argmax どうし）
  曲線（4.2(1)）:  対子の数ごとの七対子側の割合。巡目 × 通常の手の向聴数の層で重みをそろえる

  python research/chiitoitsu/analyze.py --sample runs/chiitoitsu/sample.jsonl.gz --scores runs/chiitoitsu/scores.jsonl.gz \
      --imit e8-imit --selfplay it_01000 --out runs/chiitoitsu/analysis.json
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPS = 10000
REL_DROP = 1 / 3          # 確かめ1: (b′) で相対 1/3 以上下がれば「入力が引っぱっている」
CURVE_MAX_PTS = 5.0       # 曲線: 対子2・3組で、七対子側の割合が「通常の手だけ最善」より何ポイント以上多くない（results.md で確定）


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class Table:
    """半荘ごとの (分子, 分母) を、鍵ごとに numpy の配列で持つ。ブートストラップは半荘の添え字を引き直す。"""

    def __init__(self, games):
        self.keys = sorted({k for g in games for k in g})
        self.n = len(games)
        self.num = {k: np.array([g[k][0] if k in g else 0.0 for g in games]) for k in self.keys}
        self.den = {k: np.array([g[k][1] if k in g else 0 for g in games], dtype=float) for k in self.keys}

    def has(self, k):
        return k in self.num and self.den[k].sum() > 0

    def ratio(self, k, idx=None):
        """idx: (reps, n) の添え字。None なら元のまま。"""
        if idx is None:
            d = self.den[k].sum()
            return self.num[k].sum() / d if d else float("nan")
        d = self.den[k][idx].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.num[k][idx].sum(1) / d


def boot_idx(n, reps=REPS, seed=0, chunk=1000):
    rng = np.random.default_rng(seed)
    for start in range(0, reps, chunk):
        yield rng.integers(0, n, (min(chunk, reps - start), n))


def ci_of(stat, n, reps=REPS):
    vals = np.concatenate([stat(idx) for idx in boot_idx(n, reps)])
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def per_game(sample, scores, imit, selfplay):
    """確かめ1・2 の場面を半荘ごとにまとめる。"""
    rec = {r["id"]: r for r in sample if r["set"] == "lean"}
    sc = defaultdict(dict)
    for s in scores:
        if s["set"] == "lean":
            sc[s["id"]][(s["model"], s["variant"])] = s
    games = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    sanity = {"unchanged_rows": 0, "unchanged_but_differs": 0}
    for pid, r in rec.items():
        if pid not in sc:
            continue
        lean = set(r["lean"])
        g = games[(r["sub"], r["g"])]
        g["teacher"][0] += r["act"] in lean
        g["teacher"][1] += 1
        if r["lean"]:
            g[f"teacher|{r['lean_kind']}"][0] += r["act"] in lean
            g[f"teacher|{r['lean_kind']}"][1] += 1
        for (model, v), s in sc[pid].items():
            hit = s["argmax"] is not None and int(s["argmax"]) in lean
            mass = sum(p for k, p in s["p"].items() if int(k) in lean)
            for key, val in ((f"{model}/{v}", hit), (f"{model}/{v}/mass", mass)):
                g[key][0] += val
                g[key][1] += 1
            if r["lean"]:
                g[f"{model}/{v}|{r['lean_kind']}"][0] += hit
                g[f"{model}/{v}|{r['lean_kind']}"][1] += 1
            if v == "b" and not s["changed"]:
                sanity["unchanged_rows"] += 1
                a = sc[pid].get((model, "a"))
                if a and (a["argmax"] != s["argmax"] or a["p"] != s["p"]):
                    sanity["unchanged_but_differs"] += 1
    return games, sanity


def paired(t, k1, k2):
    """k2 − k1 の割合の差と、その95%区間（同じ半荘を引き直す対の比べ）。"""
    if not (t.has(k1) and t.has(k2)):
        return None
    d = t.ratio(k2) - t.ratio(k1)
    ci = ci_of(lambda idx: t.ratio(k2, idx) - t.ratio(k1, idx), t.n)
    return {"a": t.ratio(k1), "b": t.ratio(k2), "diff": d, "ci": ci, "games": t.n}


def sub_table(games, sub):
    return Table([g for (s, _), g in games.items() if s == sub])


def check1(games, model):
    out = {}
    for sub in ("<", "="):
        gs = sub_table(games, sub)
        out[sub] = {"argmax": paired(gs, f"{model}/a", f"{model}/b"),
                    "mass": paired(gs, f"{model}/a/mass", f"{model}/b/mass"),
                    "plain": paired(gs, f"{model}/a|plain", f"{model}/b|plain"),
                    "value": paired(gs, f"{model}/a|value", f"{model}/b|value")}
    # 判定は plain の局面で行う（results.md 12/24 21:45。value の局面は人でも価値のある牌を残すために七対子へ寄る）
    r = out["<"]["plain"]
    if r and r["a"] > 0 and r["ci"]:
        rel = (r["a"] - r["b"]) / r["a"]
        out["verdict"] = {"relative_drop": rel,
                          "input_pulls": bool(rel >= REL_DROP and r["ci"][1] < 0)}
    return out


def check2(games, imit, selfplay, part="|plain"):
    """part="|plain" が判定（plain の局面）。part="" は全体（参考）。"""
    gs = sub_table(games, "<")
    t = f"teacher{part}"
    i, sp = f"{imit}/a{part}", f"{selfplay}/a{part}"
    rows = {"teacher": gs.ratio(t), imit: gs.ratio(i), selfplay: gs.ratio(sp)}
    d23 = paired(gs, i, sp)
    d12 = paired(gs, t, i)
    d13 = paired(gs, t, sp)

    def sig_up(d):
        return bool(d and d["ci"] and d["ci"][0] > 0)

    def zero(d):
        return bool(d and d["ci"] and d["ci"][0] <= 0 <= d["ci"][1])
    verdict = []
    if sig_up(d23):
        verdict.append("自己対戦で増えた（3 が 2 より高い）")
    if sig_up(d12):
        verdict.append("まね方で手本より寄った（2 が 1 より高い）")
    if zero(d23) and zero(d12) and zero(d13):
        verdict.append("3つに差が無い（手本の時点の多さかを、割合の高さで読む）")
    return {"rates": rows, "imit_minus_teacher": d12, "selfplay_minus_imit": d23,
            "selfplay_minus_teacher": d13, "verdict": verdict}


def curve(sample, scores, models):
    """対子の数ごとの七対子側の割合。層（巡目 × 通常の手の向聴数）で重みをそろえる。"""
    rec = {r["id"]: r for r in sample if r["set"] == "curve"}
    sc = defaultdict(dict)
    for s in scores:
        if s["set"] == "curve" and s["variant"] == "a":
            sc[s["id"]][s["model"]] = s
    whos = ["teacher", "chi_uniform"] + list(models)
    # 半荘ごとに {(対子, 層, 誰): [当たり, 数]}
    games = defaultdict(dict)
    strata = defaultdict(int)
    for pid, r in rec.items():
        if pid not in sc:
            continue
        side = set(r["side"])
        st = (r["tb"], min(r["reg_sh14"], 3))
        p = int(r["sub"])
        strata[(p, st)] += 1
        g = games[r["g"]]
        vals = {"teacher": r["act"] in side, "chi_uniform": len(side) / len(r["chi_best"])}
        for m in models:
            s = sc[pid].get(m)
            if s:
                vals[m] = s["argmax"] is not None and int(s["argmax"]) in side
                vals[m + "/mass"] = sum(q for k, q in s["p"].items() if int(k) in side)
        for who, v in vals.items():
            c = g.setdefault((p, st, who), [0.0, 0])
            c[0] += v
            c[1] += 1
    all_st = sorted({st for (_, st) in strata})
    weight = {st: sum(strata[(p, st)] for p in (3, 4)) for st in all_st}

    t = Table(list(games.values()))

    def weighted(p, who, idx=None):
        num = 0.0
        den = 0.0
        for st in all_st:
            k = (p, st, who)
            w = weight[st]
            if not w or not t.has(k):
                continue
            r = t.ratio(k, idx)
            ok = ~np.isnan(r) if idx is not None else not np.isnan(r)
            num = num + w * np.where(ok, r, 0.0) if idx is not None else num + (w * r if ok else 0.0)
            den = den + w * ok
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den if idx is not None else (num / den if den else float("nan"))
    out = {"strata_weights": {f"{a}|{b}": w for (a, b), w in weight.items()}, "by_pairs": {}, "checks": {}}
    for who in whos + [m + "/mass" for m in models]:
        out["by_pairs"][who] = {p: weighted(p, who) for p in (2, 3, 4, 5, 6)}
    for who in ["teacher"] + list(models):
        d43 = weighted(4, who) - weighted(3, who)
        ci = ci_of(lambda idx, w=who: weighted(4, w, idx) - weighted(3, w, idx), t.n, reps=2000)
        low = {p: 100 * weighted(p, who) for p in (2, 3)}
        out["checks"][who] = {"four_minus_three": d43, "ci": ci,
                              "rises_at_four": bool(ci and ci[0] > 0),
                              "pts_over_regular_at_2_3": low,      # 「通常の手だけ最善」の打ち方は定義から 0%
                              "not_too_high_at_2_3": all(v <= CURVE_MAX_PTS for v in low.values())}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--imit", default="e8-imit")
    ap.add_argument("--selfplay", default="it_01000")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    sample, scores = read(args.sample), read(args.scores)
    games, sanity = per_game(sample, scores, args.imit, args.selfplay)
    res = {"sanity": sanity,
           "check1": {m: check1(games, m) for m in (args.imit, args.selfplay)},
           "check2": check2(games, args.imit, args.selfplay),
           "check2_all_reference": check2(games, args.imit, args.selfplay, part=""),
           "curve": curve(sample, scores, (args.imit, args.selfplay))}
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1)[:6000])
    if sanity["unchanged_but_differs"]:
        print("注意: 入力が変わらない場面で手が変わりました。計算の誤りなので、結果を読まずに報告してください。")


if __name__ == "__main__":
    main()
