"""analyze.py の記録を集計し、一致率と95%信頼区間の表を作る。

  python -m research.tile_efficiency.report --out out/tile_efficiency

信頼区間は対局ごとのまとまりを考えた幅です（同じ対局の打牌は似るので、場面を独立とみなすより広くなります）。
書き出すもの: results.json（全部の数）と results.md（表）。
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Rate:
    """対局ごとに (当たり数, 場面数) を貯め、全体の割合と対局まとまりの信頼区間を出す。"""

    def __init__(self):
        self.g = defaultdict(lambda: [0.0, 0])

    def add(self, game, y):
        c = self.g[game]
        c[0] += float(y)
        c[1] += 1

    def result(self):
        n = sum(c[1] for c in self.g.values())
        if n == 0:
            return {"n": 0}
        y = sum(c[0] for c in self.g.values())
        p = y / n
        k = len(self.g)
        if k > 1:
            var = k / (k - 1) * sum((c[0] - p * c[1]) ** 2 for c in self.g.values()) / n ** 2
        else:
            var = p * (1 - p) / n
        half = 1.96 * math.sqrt(max(var, 0.0))
        return {"n": n, "games": k, "p": p, "lo": p - half, "hi": p + half}


def turn_bucket(t):
    return "1-6" if t <= 6 else "7-12" if t <= 12 else "13+"


def sh_bucket(s):
    return str(s) if s <= 2 else "3+"


METRICS = {
    "is_best": "受け入れ最大の牌を切った",
    "keeps": "向聴数を保った",
    "uk_ratio": "受け入れ枚数 ÷ 最大（向聴数を保った場面）",
    "random_best": "無作為に切ったときに受け入れ最大になる見込み",
    "is_best2": "受け入れ最大のうち2手先も最大の牌を切った",
    "is_best_nu": "2手先の受け入れが最大の牌を切った",
}


def collect(path):
    groups = defaultdict(lambda: defaultdict(Rate))
    dev = defaultdict(lambda: defaultdict(Rate))
    for line in gzip.open(path, "rt", encoding="utf-8"):
        r = json.loads(line)
        g = r["g"]
        defend = r["others_riichi"] > 0
        keys = [("全体", "全部"), ("強さ", r["tier"]), ("最終順位", str(r["rank"])),
                ("向聴数", sh_bucket(r["sh_before"])), ("巡目", turn_bucket(r["turn"])),
                ("他家の立直", "あり" if defend else "なし"), ("副露", "あり" if r["open"] else "なし"),
                ("強さ×他家の立直", f"{r['tier']}・{'あり' if defend else 'なし'}"),
                ("強さ×向聴数", f"{r['tier']}・{sh_bucket(r['sh_before'])}"),
                ("強さ×巡目", f"{r['tier']}・{turn_bucket(r['turn'])}")]
        if not defend:
            keys.append(("立直なしの場面・強さ×向聴数", f"{r['tier']}・{sh_bucket(r['sh_before'])}"))
        for k in keys:
            m = groups[k]
            m["is_best"].add(g, r["is_best"])
            m["keeps"].add(g, r["keeps"])
            m["random_best"].add(g, r["n_best"] / r["n_opts"])
            if r["keeps"] and r["uk_best"] > 0:
                m["uk_ratio"].add(g, r["uk"] / r["uk_best"])
            if r.get("d2"):
                m["is_best2"].add(g, r["is_best2"])
                m["is_best_nu"].add(g, r["is_best_nu"])

        # 受け入れ最大でなかった場面の理由（重なりあり）
        if not r["is_best"]:
            tier = r["tier"]
            d = dev[(tier, "あり" if defend else "なし")]
            d["向聴数を落とした"].add(g, not r["keeps"])
            if defend:
                d["現物を切った（守備）"].add(g, r.get("safe", False))
                d["現物を切り、受け入れ最大の牌は現物でなかった"].add(
                    g, r.get("safe", False) and not r.get("best_safe", False))
            d["受け入れ最大の牌にドラがあり、ドラを残した"].add(g, r["best_has_dora"] and not r["dora_cut"])
            d["受け入れ最大の牌に役牌の対子があり、残した"].add(g, r["best_yakuhai_pair"] and not r["yakuhai_pair_cut"])
            if r.get("d2"):
                d["2手先の受け入れが最大の牌を切った（形）"].add(g, r["is_best_nu"])
            if r.get("gs") is not None and r.get("gs_of_best") is not None:
                d["1向聴で、受け入れ最大より良形率の高い牌を切った（形）"].add(g, r["gs"] > r["gs_of_best"] + 1e-9)
            d["向聴数を保ち、上のどれにも当たらない"].add(g, r["keeps"] and not (
                (defend and r.get("safe", False)) or (r["best_has_dora"] and not r["dora_cut"])
                or (r["best_yakuhai_pair"] and not r["yakuhai_pair_cut"]) or r.get("is_best_nu", False)))
    return groups, dev


def fmt(res):
    if not res or res.get("n", 0) == 0:
        return "-"
    return f"{100 * res['p']:.1f}% ({100 * res['lo']:.1f}–{100 * res['hi']:.1f})"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "tile_efficiency")
    args = ap.parse_args(argv)
    groups, dev = collect(args.out / "decisions.jsonl.gz")
    res = {f"{a}|{b}": {m: r.result() for m, r in ms.items()} for (a, b), ms in groups.items()}
    devres = {f"{a}|{b}": {m: r.result() for m, r in ms.items()} for (a, b), ms in dev.items()}
    (args.out / "results.json").write_text(json.dumps({"groups": res, "deviations": devres}, ensure_ascii=False,
                                                      indent=1), encoding="utf-8")
    lines = ["| 分け方 | 区分 | 場面数 | 受け入れ最大 | 向聴数を保つ | 受け入れ÷最大 | 無作為の見込み | 2手先も最大（2手先を調べた場面） |",
             "|---|---|---:|---|---|---|---|---|"]
    order = ["全体", "強さ", "最終順位", "向聴数", "巡目", "他家の立直", "副露", "強さ×他家の立直", "強さ×向聴数",
             "立直なしの場面・強さ×向聴数", "強さ×巡目"]
    for a in order:
        for (ga, gb), ms in sorted(groups.items(), key=lambda kv: kv[0][1]):
            if ga != a:
                continue
            r = {m: x.result() for m, x in ms.items()}
            u = r.get("uk_ratio", {})
            lines.append(f"| {a} | {gb} | {r['is_best']['n']} | {fmt(r['is_best'])} | {fmt(r['keeps'])} | "
                         f"{'-' if not u.get('n') else f'{100 * u['p']:.1f}%'} | "
                         f"{100 * r['random_best']['p']:.1f}% | {fmt(r.get('is_best2'))} |")
    lines += ["", "受け入れ最大でなかった場面の内訳（重なりあり）", "",
              "| 強さ・他家の立直 | 内訳 | 割合 |", "|---|---|---|"]
    for (tier, defend), ms in sorted(dev.items()):
        for m, x in ms.items():
            lines.append(f"| {tier}・{defend} | {m} | {fmt(x.result())} (n={x.result()['n']}) |")
    (args.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
