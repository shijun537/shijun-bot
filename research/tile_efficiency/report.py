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

    def add_counts(self, game, y, n):
        c = self.g[game]
        c[0] += float(y)
        c[1] += n

    def merge(self, other):
        for game, (y, n) in other.g.items():
            self.add_counts(game, y, n)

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


VALUE = (("keep_value", "ドラ・赤を残した"), ("tanyao", "タンヤオに寄せた"), ("flush", "染め手に寄せた"),
         ("yakuhai_keep", "役牌の対子を残した"))
WAIT = (("yaochu_wait", "テンパイで么九牌の待ちを選んだ"),)
SHAPE = (("nu_over_best", "2手先の受け入れが多い牌を選んだ"), ("gs_over_best", "1向聴で良形になりやすい牌を選んだ"),
         ("furiten_avoid", "フリテンでない待ちを選んだ"))
CLASSES = ("降り（立直者の現物を切った）", "打点", "么九牌の待ち", "形", "僅差（受け入れが最大の9割以上）",
           "向聴数を落とした", "孤立した字牌を残した", "どれでもない")


def reason_class(r):
    """外れを1つの理由に分ける（CLASSES の順で先に当たったもの）。

    観点は2つ: 守備（降り）と攻め（打点・么九牌の待ち）。形・僅差は攻めの残りの内訳。
    """
    if r["others_riichi"] > 0 and r.get("safe"):
        return CLASSES[0]
    if any(r.get(k) for k, _ in VALUE):
        return "打点"
    if any(r.get(k) for k, _ in WAIT):
        return "么九牌の待ち"
    if any(r.get(k) for k, _ in SHAPE):
        return "形"
    if r["keeps"] and r["uk_best"] > 0 and r["uk"] / r["uk_best"] >= 0.9:
        return CLASSES[4]
    if not r["keeps"]:
        return "向聴数を落とした"
    if r.get("keep_honor"):
        return "孤立した字牌を残した"
    return "どれでもない"


def dora_bucket(n):
    return "0枚" if n == 0 else "1枚" if n == 1 else "2枚以上"


def last_bucket(place, gap):
    """ラス回避を見るための順位と点差の区分"""
    if place == 4:
        return "4位", ("3位まで4000点未満" if gap > -4000 else "3位まで4000点以上")
    if place == 3:
        return "3位", ("ラスと4000点未満" if gap < 4000 else "ラスと4000〜11900点" if gap < 12000 else "ラスと12000点以上")
    return "1・2位", "—"


def collect(path, examples=None, pushfold=None, situation=None, reading=None, lastavoid=None, win=None):
    groups = defaultdict(lambda: defaultdict(Rate))
    dev = defaultdict(lambda: defaultdict(Rate))
    for line in gzip.open(path, "rt", encoding="utf-8"):
        r = json.loads(line)
        g = r["g"]
        if r.get("gs") is not None and r.get("gs_of_best") is not None:
            r["gs_over_best"] = r["gs"] > r["gs_of_best"] + 1e-9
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
            # 2手先の割合は、外れかどうかに関係なく選んだ場面だけで数える（d2_sample の無い古い記録は d2 のまま）
            if r.get("d2") and r.get("d2_sample", True):
                m["is_best2"].add(g, r["is_best2"])
                m["is_best_nu"].add(g, r["is_best_nu"])

        # もう1つの物差し（k枚以内の和了確率）を計算した場面: 同じ場面で2つの物差しの一致率を比べる
        if win is not None and "wp" in r:
            sh = sh_bucket(r["sh_before"])
            for key in (("全部", "全部", "全部"), (r["tier"], "全部", "全部"),
                        (r["tier"], "あり" if defend else "なし", "全部"),
                        (r["tier"], "あり" if defend else "なし", sh)):
                m = win[key]
                m["受け入れ最大"].add(g, r["is_best"])
                m["和了確率最大"].add(g, r["is_best_win"])
                m["2つが重なる"].add(g, r["win_agree"])
                if r["wp_best"] > 0:
                    m["和了確率÷最大"].add(g, r["wp"] / r["wp_best"])
                    m["受け入れ最大の和了確率÷最大"].add(g, r["wp_of_ukbest"] / r["wp_best"])

        # 点数状況: 立直のない場面で、局の始めの順位とオーラスかどうかごとの一致率と、外れのうち打点に寄せた割合
        if situation is not None and not defend and "place" in r and "last_kyoku" in r:
            key = (r["tier"], "オーラス" if r["last_kyoku"] else "それ以外", r["place"])
            situation[key]["受け入れ最大"].add(g, r["is_best"])
            if not r["is_best"] and "tanyao" in r:
                situation[key]["外れのうち打点"].add(g, any(r.get(k) for k, _ in VALUE))

        # ラス回避: 局の始めの順位とラスとの点差ごとに、立直のない場面の外れのうち打点に寄せた割合と、
        # 押し引きの場面（他家立直・現物あり・受け入れ最大は現物でない）でテンパイと1向聴のときに降りた割合
        if lastavoid is not None and "gap_last" in r:
            key = (r["tier"],) + last_bucket(r["place"], r["gap_last"])
            m = lastavoid[key]
            if not defend:
                m["受け入れ最大"].add(g, r["is_best"])
                if not r["is_best"] and "tanyao" in r:
                    m["外れのうち打点"].add(g, any(r.get(k) for k, _ in VALUE))
            elif r.get("any_safe") and not r.get("best_safe") and "n_dora" in r and r["sh_before"] <= 1:
                m["降りた（テンパイ）" if r["sh_before"] == 0 else "降りた（1向聴）"].add(g, bool(r.get("safe")))

        # 立直前の読み: 立直していない相手が本当はテンパイの場面で、受け入れ最大の牌が当たり牌かどうかで一致率を比べる
        if reading is not None and not defend and r.get("dama_tenpai"):
            danger = "最大の牌がどれも当たり牌" if r["best_danger"] else (
                "最大の牌の一部が当たり牌" if r["best_any_danger"] else "最大の牌は当たり牌でない")
            reading[(r["tier"], sh_bucket(r["sh_before"]), danger)]["受け入れ最大"].add(g, r["is_best"])
            reading[(r["tier"], sh_bucket(r["sh_before"]), danger)]["当たり牌を切った"].add(g, r["act_danger"])

        # 押し引き: 他家の立直を受け、現物はあるが受け入れ最大の牌はどれも現物でない（押すか降りるかが分かれる）場面
        if pushfold is not None and defend and r.get("any_safe") and not r.get("best_safe") and "n_dora" in r:
            key = (r["tier"], sh_bucket(r["sh_before"]), dora_bucket(r["n_dora"]))
            pushfold[key]["降り"].add(g, bool(r.get("safe")))
            pushfold[key]["押し"].add(g, r["is_best"])

        # 外れを守備（降り）と攻め（打点・么九牌の待ち）の観点で分ける。
        # 立直のない場面は2手先まで計算した場面だけ（形を判定するため）。立直のある場面は全部（形は2手先なしで判定）
        if not r["is_best"] and "tanyao" in r and (defend or r.get("d2") or r["sh_before"] == 0):
            c = reason_class(r)
            rr = dev[("理由", f"{r['tier']}・立直{'あり' if defend else 'なし'}")]
            for name in CLASSES:
                if defend or name != CLASSES[0]:
                    rr["分類: " + name].add(g, c == name)
            for k, name in VALUE + WAIT + SHAPE:
                rr["重なりあり: " + name].add(g, bool(r.get(k)))
            if defend:
                rr["重なりあり: 現物を切り、向聴数も落とした（手を崩して降りた）"].add(g, bool(r.get("safe")) and not r["keeps"])
            for kind in ("役牌", "客風", "両方"):
                rr[f"重なりあり: 孤立した字牌（{kind}）を残した"].add(g, r.get("keep_honor") == kind)
            rr["重なりあり: まだ1枚も見えていない字牌を残した"].add(g, bool(r.get("keep_honor")) and r.get("keep_honor_seen") == 0)
            if examples is not None and r["tier"] == "top" and not defend:
                examples.append({"hand": r["hand"], "cut": r["act_name"], "best": r["best_names"], "turn": r["turn"],
                                 "uk": r["uk"], "uk_best": r["uk_best"], "class": c,
                                 "why": [n for k, n in VALUE + SHAPE if r.get(k)]})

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
    examples = []
    pushfold = defaultdict(lambda: defaultdict(Rate))
    situation = defaultdict(lambda: defaultdict(Rate))
    reading = defaultdict(lambda: defaultdict(Rate))
    lastavoid = defaultdict(lambda: defaultdict(Rate))
    win = defaultdict(lambda: defaultdict(Rate))
    groups, dev = collect(args.out / "decisions.jsonl.gz", examples, pushfold, situation, reading, lastavoid, win)
    res = {f"{a}|{b}": {m: r.result() for m, r in ms.items()} for (a, b), ms in groups.items()}
    devres = {f"{a}|{b}": {m: r.result() for m, r in ms.items()} for (a, b), ms in dev.items()}
    (args.out / "results.json").write_text(json.dumps({"groups": res, "deviations": devres}, ensure_ascii=False,
                                                      indent=1), encoding="utf-8")
    lines = ["| 分け方 | 区分 | 場面数 | 受け入れ最大 | 向聴数を保つ | 受け入れ÷最大 | 無作為の見込み | 2手先も最大（無作為に選んだ場面） |",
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
                         f"{'-' if not u.get('n') else format(100 * u['p'], '.1f') + '%'} | "
                         f"{100 * r['random_best']['p']:.1f}% | {fmt(r.get('is_best2'))} |")
    lines += ["", "受け入れ最大でなかった場面の内訳（重なりあり）", "",
              "| 強さ・他家の立直 | 内訳 | 割合 |", "|---|---|---|"]
    for (tier, defend), ms in sorted(dev.items()):
        for m, x in ms.items():
            lines.append(f"| {tier}・{defend} | {m} | {fmt(x.result())} (n={x.result()['n']}) |")
    if pushfold:
        lines += ["", "押し引き: 他家の立直を受け、現物はあるが受け入れ最大の牌はどれも現物でない場面で、現物を切った（降りた）割合",
                  "（「押し」は受け入れ最大の牌を切った割合。ドラは手牌と副露のドラと赤5の数）", "",
                  "| 強さ | 向聴数 | ドラ | 場面数 | 降りた | 押した |", "|---|---|---|---:|---|---|"]
        for (tier, sh, db), ms in sorted(pushfold.items()):
            f, p = ms["降り"].result(), ms["押し"].result()
            lines.append(f"| {tier} | {sh} | {db} | {f['n']} | {fmt(f)} | {fmt(p)} |")
        res_pf = {f"{t}|{sh}|{db}": {m: x.result() for m, x in ms.items()} for (t, sh, db), ms in pushfold.items()}
        data = json.loads((args.out / "results.json").read_text(encoding="utf-8"))
        data["pushfold"] = res_pf
        (args.out / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    extra = {}
    if situation:
        lines += ["", "点数状況: 立直のない場面で、局の始めの順位とオーラスかどうかごとに、受け入れ最大を切った割合と、外れのうち打点に寄せた割合", "",
                  "| 強さ | 局 | 局の始めの順位 | 場面数 | 受け入れ最大 | 外れのうち打点 |", "|---|---|---|---:|---|---|"]
        for (tier, last, place), ms in sorted(situation.items()):
            a, v = ms["受け入れ最大"].result(), ms["外れのうち打点"].result()
            lines.append(f"| {tier} | {last} | {place}位 | {a['n']} | {fmt(a)} | {fmt(v)} |")
        extra["situation"] = {f"{t}|{l}|{p}": {m: x.result() for m, x in ms.items()} for (t, l, p), ms in situation.items()}
    if lastavoid:
        lines += ["", "ラス回避: 局の始めの順位とラスとの点差ごとに、立直のない場面で受け入れ最大を切った割合と外れのうち打点に寄せた割合、"
                  "押し引きの場面（他家の立直を受け、現物はあるが受け入れ最大の牌は現物でない）で降りた割合", "",
                  "| 強さ | 局の始めの順位 | ラスとの点差 | 場面数（立直なし） | 受け入れ最大 | 外れのうち打点 | 降りた（テンパイ） | 降りた（1向聴） |",
                  "|---|---|---|---:|---|---|---|---|"]
        order_p = {"1・2位": 0, "3位": 1, "4位": 2}
        for (tier, pl, gp), ms in sorted(lastavoid.items(), key=lambda kv: (kv[0][0], order_p[kv[0][1]], kv[0][2])):
            a = ms["受け入れ最大"].result()
            cells = [fmt(ms[m].result()) + f" (n={ms[m].result()['n']})" if ms[m].result()["n"] else "—"
                     for m in ("外れのうち打点", "降りた（テンパイ）", "降りた（1向聴）")]
            lines.append(f"| {tier} | {pl} | {gp} | {a['n']} | {fmt(a) if a['n'] else '—'} | " + " | ".join(cells) + " |")
        extra["lastavoid"] = {"|".join(k): {m: x.result() for m, x in ms.items()} for k, ms in lastavoid.items()}
    if reading:
        lines += ["", "立直前の読み: 立直していない相手が本当はテンパイ（フリテンを除く）の場面。受け入れ最大の牌が当たり牌のとき、切るのを避けているか", "",
                  "| 強さ | 向聴数 | 受け入れ最大の牌 | 場面数 | 受け入れ最大を切った | 当たり牌を切った |", "|---|---|---|---:|---|---|"]
        for (tier, sh, danger), ms in sorted(reading.items()):
            a, d = ms["受け入れ最大"].result(), ms["当たり牌を切った"].result()
            lines.append(f"| {tier} | {sh} | {danger} | {a['n']} | {fmt(a)} | {fmt(d)} |")
        extra["reading"] = {f"{t}|{sh}|{d}": {m: x.result() for m, x in ms.items()} for (t, sh, d), ms in reading.items()}
    if win:
        lines += ["", "2つの物差しの比較: k枚以内の和了確率（Li & Yan 2019）を計算した場面だけで、受け入れ最大と和了確率最大の一致率を並べる",
                  "（k = 向聴数 + 1 + 寄り道の枚数。自分のツモだけで和了形になる確率。「÷最大」はその場面の最大の和了確率に対する割合）", "",
                  "| 強さ | 他家の立直 | 向聴数 | 場面数 | 受け入れ最大 | 和了確率最大 | 2つが重なる | 和了確率÷最大 | 受け入れ最大の和了確率÷最大 |",
                  "|---|---|---|---:|---|---|---|---|---|"]
        for (tier, defend, sh), ms in sorted(win.items()):
            r = {m: x.result() for m, x in ms.items()}
            q = lambda name: "-" if not r.get(name, {}).get("n") else f"{100 * r[name]['p']:.1f}%"  # noqa: E731
            lines.append(f"| {tier} | {defend} | {sh} | {r['受け入れ最大']['n']} | {fmt(r['受け入れ最大'])} | "
                         f"{fmt(r['和了確率最大'])} | {fmt(r['2つが重なる'])} | {q('和了確率÷最大')} | "
                         f"{q('受け入れ最大の和了確率÷最大')} |")
        extra["win"] = {f"{t}|{d}|{sh}": {m: x.result() for m, x in ms.items()} for (t, d, sh), ms in win.items()}
    if extra:
        data = json.loads((args.out / "results.json").read_text(encoding="utf-8"))
        data.update(extra)
        (args.out / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    if examples:
        import random
        random.Random(0).shuffle(examples)
        lines += ["", "上位ボットが立直のない場面で受け入れ最大を外した例（無作為に15）", "",
                  "| 手牌（14枚） | 巡目 | 切った牌 | 受け入れ最大の牌 | 受け入れ | 分類 | 当たった理由 |", "|---|---|---|---|---|---|---|"]
        for x in examples[:15]:
            lines.append(f"| {x['hand']} | {x['turn']} | {x['cut']} | {' '.join(x['best'])} | {x['uk']}/{x['uk_best']} | "
                         f"{x['class']} | {'、'.join(x['why']) or '-'} |")
    (args.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
