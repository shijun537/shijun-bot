"""何切る練習アプリ向けに、上位ボットの打ち方を覚えやすい決まりにまとめる。

analyze.py の出力（decisions.jsonl.gz、--light でもよい）から、次の2つを作ります。

1. 押し引きの決まり: 他家の立直を受け、現物はあるが受け入れ最大の牌は現物でない場面で、
   向聴数とドラの数ごとに、上位ボットが押したか降りたか。
   あわせて「立直者に親がいるか」と「巡目」で分け直し、決まりに例外を足すと当たる割合が上がるかを確かめます
   （相手の打点と自分の和了の見込みの目安。Mizukami & Tsuruoka, IEEE CIG 2015 の相手モデルを参考にした分け方）
2. 孤立した役牌の決まり: 立直のない場面で、手に1枚だけの役牌が受け入れ最大の牌に入っているとき、
   巡目と場に見えている枚数ごとに、上位ボットが残したか

決まりは対局の半分（学ぶ側）で作り、残りの半分（確かめる側）で当たる割合を出します（反証）。
あわせて、決まりに合う上位ボットの打牌から、何切る問題を10問ほど選びます。

    python -m research.tile_efficiency.rules --out out/tile_efficiency_light

out に rules.md と rules.json を書きます。
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.tile_efficiency.report import Rate, dora_bucket, fmt, sh_bucket  # noqa: E402

SH_ORDER = ["0", "1", "2", "3+"]
SH_NAME = {"0": "テンパイ", "1": "1向聴", "2": "2向聴", "3+": "3向聴以上"}
DORA_ORDER = ["0枚", "1枚", "2枚以上"]


def half(gid: str) -> int:
    """0 = 決まりを作る側、1 = 確かめる側（対局ごとに固定）"""
    return zlib.crc32(gid.encode()) % 2


def turn_bucket(t: int) -> str:
    return "1〜6巡目" if t <= 6 else "7〜12巡目" if t <= 12 else "13巡目以降"


TURN_ORDER = ["1〜6巡目", "7〜12巡目", "13巡目以降"]


def seen_bucket(n: int) -> str:
    return "まだ見えていない" if n == 0 else "1枚以上見えている"


SEEN_ORDER = ["まだ見えていない", "1枚以上見えている"]

DEALER_ORDER = ["子の立直だけ", "親の立直あり"]


def dealer_bucket(r) -> str:
    return "親の立直あり" if r["riichi_dealer"] else "子の立直だけ"


# 押し引きの分け直し: 名前 → (場面から分け方の値を出す関数, 値の並び)
SPLITS = {"立直者に親がいるか": (dealer_bucket, DEALER_ORDER),
          "巡目": (lambda r: turn_bucket(r["turn"]), TURN_ORDER)}


def is_conflict(r) -> bool:
    return r["others_riichi"] > 0 and r.get("any_safe") and not r.get("best_safe") and "n_dora" in r


def is_yakuhai_scene(r) -> bool:
    return r["others_riichi"] == 0 and r.get("iso_yakuhai_best")


def load(path: Path):
    for line in gzip.open(path, "rt", encoding="utf-8"):
        yield json.loads(line)


def learn_majority(cells, order_rows, order_cols, measure):
    """各マスで measure が半分を超えたかどうか（学ぶ側の数だけで決める）"""
    out = {}
    for a in order_rows:
        for b in order_cols:
            res = cells.get((a, b), {}).get(measure)
            if res is not None and res.result()["n"] > 0:
                out[(a, b)] = res.result()["p"] > 0.5
    return out


def pushfold_text(push):
    """向聴数ごとに「ドラ何枚から押すか」の短い決まりにする"""
    lines = []
    for sh in SH_ORDER:
        cols = [push.get((sh, d)) for d in DORA_ORDER]
        known = [c for c in cols if c is not None]
        if not known:
            continue
        if all(known):
            lines.append(f"{SH_NAME[sh]}は押す")
        elif not any(known):
            lines.append(f"{SH_NAME[sh]}は降りる")
        else:
            first = next(d for d, c in zip(DORA_ORDER, cols) if c)
            lines.append(f"{SH_NAME[sh]}はドラ{first}なら押す（それより少なければ降りる）")
    return lines


def yakuhai_text(keep):
    lines = []
    for t in TURN_ORDER:
        cols = [keep.get((t, s)) for s in SEEN_ORDER]
        known = [c for c in cols if c is not None]
        if not known:
            continue
        if all(known):
            lines.append(f"{t}は、孤立した役牌は受け入れ最大でも残す")
        elif not any(known):
            lines.append(f"{t}は、孤立した役牌も受け入れどおりに切ってよい")
        else:
            which = [s for s, c in zip(SEEN_ORDER, cols) if c]
            lines.append(f"{t}は、{'・'.join(which)}役牌だけ残す")
    return lines


def problem(r, kind, rule):
    lines = [f"- 手牌: {r['hand']}", f"- 巡目: {r['turn']}　ドラ: {'・'.join(r.get('dora_names') or []) or '（記録なし）'}"]
    if kind == "押し引き":
        lines.append(f"- 他家が立直している。手の中の現物: {'・'.join(r.get('safe_names') or []) or 'なし'}")
    lines += [f"- 受け入れ最大の打牌: {'・'.join(r['best_names'])}（受け入れ {r['uk_best']}枚）",
              f"- 上位ボットの打牌: **{r['act_name']}**（受け入れ {r['uk']}枚）",
              f"- 決まり: {rule}"]
    return lines


def split_section(pfs, push, res):
    """押し引きの決まりを分け方ごとに分け直し、例外を足すと確かめる側で当たる割合が上がるかを書く。

    例外 = 学ぶ側の上位ボットで、分けたマスの多数派が元の決まり（向聴数 × ドラ）と逆になったマス。
    確かめる側の上位ボットで、元の決まりと例外つきの決まりの当たりを同じ場面で比べ、
    対局ごとの差の 95% 区間の下限が 0 より上なら「採る」とします。
    """
    lines = ["", "## 決まり1の分け直し（立直者に親がいるか・巡目）", "",
             "向聴数 × ドラの決まりに、分け方ごとの例外を足して確かめる側で比べました。"
             "差は「例外つきで当たった割合 − 元の決まりで当たった割合」（同じ場面、対局まとまりの 95% 区間）です。", ""]
    res["pushfold_splits"] = {}
    for name, (_, order) in SPLITS.items():
        learn = {k[1:]: v for k, v in pfs[name][0].items() if k[0] == "top"}
        cells3 = learn_majority({(k[0], (k[1], k[2])): v for k, v in learn.items()},
                                SH_ORDER, [(d, x) for d in DORA_ORDER for x in order], "押した")
        exceptions = {}
        for (sh, (d, x)), p3 in cells3.items():
            base = push.get((sh, d))
            if base is not None and p3 != base:
                exceptions[(sh, d, x)] = p3
        # 確かめる側（上位ボット）: 元の決まりと例外つきの決まりの当たり
        base_acc, new_acc, diff = Rate(), Rate(), Rate()
        for k, ms in pfs[name][1].items():
            if k[0] != "top" or k[1:3] not in push:
                continue
            pb = push[k[1:3]]
            pn = exceptions.get(k[1:], pb)
            for gid, (y, n) in ms["押した"].g.items():
                yb = y if pb else n - y
                yn = y if pn else n - y
                base_acc.add_counts(gid, yb, n)
                new_acc.add_counts(gid, yn, n)
                diff.add_counts(gid, yn - yb, n)
        d = diff.result()
        adopt = bool(exceptions) and d.get("n", 0) > 0 and d["lo"] > 0
        ex_text = [f"{SH_NAME[sh]}・ドラ{dd}・{x}は{'押す' if p else '降りる'}"
                   for (sh, dd, x), p in sorted(exceptions.items(), key=lambda kv: (SH_ORDER.index(kv[0][0]),
                                                DORA_ORDER.index(kv[0][1]), order.index(kv[0][2])))]
        res["pushfold_splits"][name] = {"exceptions": ex_text, "base": base_acc.result(), "with_exceptions": new_acc.result(),
                                        "diff": d, "adopt": adopt}
        lines += [f"### {name}", ""]
        lines += ([f"- 例外: {x}" for x in ex_text] if ex_text else ["- 例外なし（どのマスも元の決まりと同じ向き）"]) + [""]
        lines += ["| 確かめる側（上位） | 元の決まり | 例外つき | 差 |", "|---|---|---|---|",
                  f"| 当たり (n={base_acc.result().get('n', 0)}) | {fmt(base_acc.result())} | {fmt(new_acc.result())} | "
                  + ("-" if d.get("n", 0) == 0 else f"{100 * d['p']:+.1f}pt ({100 * d['lo']:+.1f}〜{100 * d['hi']:+.1f})")
                  + " |", "",
                  ("→ 例外を採る（差の下限が 0 より上）" if adopt else "→ 例外は採らない（元の決まりのまま）"), ""]
        lines += [f"{name}ごとの、上位ボットが押した割合（全対局）", "",
                  "| 向聴数 | ドラ | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
        both = defaultdict(Rate)
        for h in (0, 1):
            for k, ms in pfs[name][h].items():
                if k[0] == "top":
                    both[k[1:]].merge(ms["押した"])
        for sh in SH_ORDER:
            for dd in DORA_ORDER:
                if not any((sh, dd, x) in both for x in order):
                    continue
                lines.append(f"| {SH_NAME[sh]} | {dd} | " + " | ".join(
                    (fmt(both[(sh, dd, x)].result()) + f" (n={both[(sh, dd, x)].result()['n']})")
                    if (sh, dd, x) in both else "-" for x in order) + " |")
        lines.append("")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "tile_efficiency")
    ap.add_argument("--problems", type=int, default=10, help="何切る問題の数")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    run = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
    light = bool(run.get("params", {}).get("light"))

    # 学ぶ側と確かめる側に分けて、マスごとの割合を数える
    pf = [defaultdict(lambda: defaultdict(Rate)) for _ in range(2)]     # (向聴数, ドラ) -> 押した
    yk = [defaultdict(lambda: defaultdict(Rate)) for _ in range(2)]     # (巡目, 見えた枚数) -> 残した
    guest = [defaultdict(lambda: defaultdict(Rate)) for _ in range(2)]  # 客風（比べるため）
    pfs = {name: [defaultdict(lambda: defaultdict(Rate)) for _ in range(2)] for name in SPLITS}
    has_split = False   # 古い decisions.jsonl.gz には riichi_dealer が無い（そのときは分け直しを書かない）
    recs_pf, recs_yk = [], []
    top_dev = defaultdict(int)  # 上位ボットの外れの数（全部の場面を数えたときだけ使う）
    for r in load(args.out / "decisions.jsonl.gz"):
        h, g = half(r["g"]), r["g"]
        tiers = [r["tier"], "全ボット"]
        if is_conflict(r):
            key = (sh_bucket(r["sh_before"]), dora_bucket(r["n_dora"]))
            for t in tiers:
                pf[h][(t,) + key]["押した"].add(g, not r.get("safe"))
                pf[h][(t,) + key]["受け入れ最大"].add(g, r["is_best"])
            if r["tier"] == "top":
                recs_pf.append(r)
            if "riichi_dealer" in r:
                has_split = True
                for name, (fn, _) in SPLITS.items():
                    for t in tiers:
                        pfs[name][h][(t,) + key + (fn(r),)]["押した"].add(g, not r.get("safe"))
        if is_yakuhai_scene(r):
            key = (turn_bucket(r["turn"]), seen_bucket(r.get("iso_yakuhai_seen", 0)))
            for t in tiers:
                yk[h][(t,) + key]["残した"].add(g, not r["cut_iso_yakuhai"])
                yk[h][(t,) + key]["受け入れ最大"].add(g, r["is_best"])
            if r["tier"] == "top":
                recs_yk.append(r)
        if r["others_riichi"] == 0 and r.get("iso_guest_best"):
            for t in tiers:
                guest[h][(t, turn_bucket(r["turn"]))]["残した"].add(g, not r["cut_iso_guest"])
        if r["tier"] == "top" and not r["is_best"]:
            top_dev["all"] += 1

    def table(cells, tier):
        return {k[1:]: v for k, v in cells.items() if k[0] == tier}

    push = learn_majority(table(pf[0], "top"), SH_ORDER, DORA_ORDER, "押した")
    keep = learn_majority(table(yk[0], "top"), TURN_ORDER, SEEN_ORDER, "残した")
    pf_rule, yk_rule = pushfold_text(push), yakuhai_text(keep)

    # 確かめる側で、決まりどおりだった割合（決まりが無いマスは数えない）
    def accuracy(cells, rule, measure, tier):
        acc, base = Rate(), Rate()
        for k, ms in cells.items():
            if k[0] != tier or k[1:] not in rule:
                continue
            pred = rule[k[1:]]
            for gid, (y, n) in ms[measure].g.items():
                acc.add_counts(gid, y if pred else n - y, n)
            base.merge(ms["受け入れ最大"])
        return acc.result(), base.result()

    res = {"light": light, "pushfold_rule": pf_rule, "yakuhai_rule": yk_rule, "check": {}}
    lines = ["# 何切る練習アプリ向けの決まり（上位ボットから）", "",
             f"牌譜: {', '.join(run.get('zips', []))}、調べた対局 {run.get('games_analyzed')}"
             + ("（軽い実行: 押し引きと孤立した字牌の場面だけ）" if light else ""), "",
             "決まりは対局の半分で作り、残りの半分で当たる割合を確かめました（反証）。", "",
             "## 決まり1: 押し引き（他家の立直を受け、現物はあるが受け入れ最大の牌は現物でないとき）", ""]
    lines += [f"- {x}" for x in pf_rule] + [""]
    lines += ["| 確かめる側 | 決まりどおり | 受け入れ最大どおり |", "|---|---|---|"]
    for tier in ("top", "other", "few"):
        a, b = accuracy(pf[1], push, "押した", tier)
        res["check"][f"pushfold|{tier}"] = {"rule": a, "efficiency": b}
        lines.append(f"| {tier} | {fmt(a)} (n={a.get('n', 0)}) | {fmt(b)} |")
    lines += ["", "向聴数とドラごとの、上位ボットが押した割合（全対局）", "",
              "| 向聴数 | " + " | ".join(DORA_ORDER) + " |", "|---|" + "---|" * len(DORA_ORDER)]
    both = defaultdict(Rate)
    for h in (0, 1):
        for k, ms in pf[h].items():
            if k[0] == "top":
                both[k[1:]].merge(ms["押した"])
    for sh in SH_ORDER:
        lines.append(f"| {SH_NAME[sh]} | " + " | ".join(
            (fmt(both[(sh, d)].result()) + f" (n={both[(sh, d)].result()['n']})") if (sh, d) in both else "-"
            for d in DORA_ORDER) + " |")

    lines += ["", "## 決まり2: 孤立した役牌（立直のない場面で、手に1枚だけの役牌が受け入れ最大に入っているとき）", ""]
    lines += [f"- {x}" for x in yk_rule] + [""]
    lines += ["| 確かめる側 | 決まりどおり | 受け入れ最大どおり |", "|---|---|---|"]
    for tier in ("top", "other", "few"):
        a, b = accuracy(yk[1], keep, "残した", tier)
        res["check"][f"yakuhai|{tier}"] = {"rule": a, "efficiency": b}
        lines.append(f"| {tier} | {fmt(a)} (n={a.get('n', 0)}) | {fmt(b)} |")
    lines += ["", "巡目と見えた枚数ごとの、上位ボットが孤立した役牌を残した割合（全対局）。比べるため客風も並べます", "",
              "| 巡目 | " + " | ".join(SEEN_ORDER) + " | 客風（孤立） |", "|---|---|---|---|"]
    yb, gb = defaultdict(Rate), defaultdict(Rate)
    for h in (0, 1):
        for k, ms in yk[h].items():
            if k[0] == "top":
                yb[k[1:]].merge(ms["残した"])
        for k, ms in guest[h].items():
            if k[0] == "top":
                gb[k[1]].merge(ms["残した"])
    for t in TURN_ORDER:
        cells = [(fmt(yb[(t, s)].result()) + f" (n={yb[(t, s)].result()['n']})") if (t, s) in yb else "-"
                 for s in SEEN_ORDER]
        gc = (fmt(gb[t].result()) + f" (n={gb[t].result()['n']})") if t in gb else "-"
        lines.append(f"| {t} | " + " | ".join(cells) + f" | {gc} |")

    # 2つの決まりで、上位ボットの外れをどれだけ説明できるか（全部の場面を数えたときだけ）
    if not light and top_dev["all"]:
        explained = 0
        for r in recs_pf:
            k = (sh_bucket(r["sh_before"]), dora_bucket(r["n_dora"]))
            if not r["is_best"] and r.get("safe") and push.get(k) is False:
                explained += 1
        for r in recs_yk:
            k = (turn_bucket(r["turn"]), seen_bucket(r.get("iso_yakuhai_seen", 0)))
            if not r["is_best"] and not r["cut_iso_yakuhai"] and keep.get(k):
                explained += 1
        share = explained / top_dev["all"]
        res["explained_top_deviations"] = {"explained": explained, "all": top_dev["all"], "share": share}
        lines += ["", f"上位ボットが受け入れ最大を外した {top_dev['all']} 場面のうち、2つの決まりで説明できるのは "
                  f"{explained} 場面（{100 * share:.1f}%）です。"]

    # 何切る問題: 決まりに合い、受け入れ最大とは違う牌を切った上位ボットの打牌から選ぶ
    rng = random.Random(args.seed)
    cand_pf = [r for r in recs_pf if not r["is_best"] and r.get("safe") and "hand" in r
               and push.get((sh_bucket(r["sh_before"]), dora_bucket(r["n_dora"]))) is False]
    cand_yk = [r for r in recs_yk if not r["is_best"] and not r["cut_iso_yakuhai"] and "hand" in r
               and keep.get((turn_bucket(r["turn"]), seen_bucket(r.get("iso_yakuhai_seen", 0))))]
    key = lambda r: (r["g"], r["seat"], r["ky"], r["turn"])  # noqa: E731  読んだ順によらず同じ問題を選ぶ
    cand_pf.sort(key=key)
    cand_yk.sort(key=key)
    rng.shuffle(cand_pf)
    rng.shuffle(cand_yk)
    n_pf = min(len(cand_pf), args.problems // 2)
    n_yk = min(len(cand_yk), args.problems - n_pf)
    n_pf = min(len(cand_pf), args.problems - n_yk)
    lines += ["", "## 何切る問題（上位ボットの実際の打牌から）", ""]
    probs, seen_hands, no = [], set(), 0
    for kind, cand, n in (("押し引き", cand_pf, n_pf), ("孤立した役牌", cand_yk, n_yk)):
        taken = 0
        for r in cand:
            if taken >= n:
                break
            if r["hand"] in seen_hands:
                continue
            seen_hands.add(r["hand"])
            taken += 1
            no += 1
            if kind == "押し引き":
                k = (sh_bucket(r["sh_before"]), dora_bucket(r["n_dora"]))
                rule = f"{SH_NAME[k[0]]}でドラ{k[1]}は降りる"
            else:
                k = (turn_bucket(r["turn"]), seen_bucket(r.get("iso_yakuhai_seen", 0)))
                rule = f"{k[0]}の、{k[1]}孤立した役牌は残す"
            lines += [f"### 問{no}（{kind}）", ""] + problem(r, kind, rule) + [""]
            probs.append({"kind": kind, "hand": r["hand"], "turn": r["turn"], "dora": r.get("dora_names"),
                          "safe": r.get("safe_names"), "best": r["best_names"], "answer": r["act_name"],
                          "uk": r["uk"], "uk_best": r["uk_best"], "rule": rule})
    res["problems"] = probs
    if has_split:
        lines += split_section(pfs, push, res)
    (args.out / "rules.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "rules.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
