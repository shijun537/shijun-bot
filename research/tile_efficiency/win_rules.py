"""2つの物差し（受け入れ最大 と k枚以内の和了確率）で判断が分かれる場面を調べ、人が使える決まりにできるかを見る。

  python -m research.tile_efficiency.analyze --zip <日>.zip --no-depth2 --win-extra 1 --games 300 --minutes 60
  python -m research.tile_efficiency.win_rules

観点1: 分かれた場面で、上位ボットとその他のボットが、それぞれどちらの物差しの牌を切ったか。
        差がなければ「新しい物差しは打牌の説明を良くしない」と結論する。
観点2: 分かれる場面を「受け入れの差が N 枚以内なら、良形の受け入れが多いほうを切る」という決まりに置き換え、
        その決まりで和了確率の最善をどれだけ当てられるか、上位ボットの打牌をどれだけ説明できるかを出す。
        良形の受け入れ = 1向聴なら「引くと良い待ち（理論枚数5枚以上）のテンパイになる有効牌」の枚数、
                         テンパイなら「引いて切り替えると待ちが広がる牌」の枚数（人が手で数えられるもの）。
        N は対局を2つに分けた片方（A）で選び、もう片方（B）で確かめる（同じデータで選んで測ると良く見えるため）。

数えるのは、他家の立直がない場面だけです（和了確率は自分のツモだけの計算なので）。
書き出すもの: out/tile_efficiency/win_rules.json と win_rules.md
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.tile_efficiency.report import Rate, fmt  # noqa: E402
from tileeff.tiles import tile_name  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = (0, 1, 2, 4, 6, 8)


def rule_choice(wopts, n):
    """受け入れ最大から n 枚以内の打牌のうち、良形の受け入れが最大のもの（同点なら受け入れが多いもの）。"""
    u = max(o[1] for o in wopts)
    cand = [o for o in wopts if o[1] >= u - n]
    g = max(o[3] for o in cand)
    cand = [o for o in cand if o[3] == g]
    k = max(o[1] for o in cand)
    return {o[0] for o in cand if o[1] == k}


def half(game_id):
    return "A" if zlib.crc32(str(game_id).encode()) % 2 == 0 else "B"


def load(path):
    out = []
    for line in gzip.open(path, "rt", encoding="utf-8"):
        r = json.loads(line)
        if "wp" in r and "wopts" in r and r["others_riichi"] == 0 and r["wp_best"] > 0:
            out.append(r)
    return out


def sets(r):
    u = max(o[1] for o in r["wopts"])
    uk_best = {o[0] for o in r["wopts"] if o[1] == u}
    # wopts の和了確率は小数6桁に丸めてあるので、最大の値も丸めて比べる
    w = round(r["wp_best"], 6)
    win_best = {o[0] for o in r["wopts"] if abs(o[2] - w) < 1e-9}
    return uk_best, win_best


def summarize(recs):
    view1 = defaultdict(lambda: defaultdict(Rate))   # (強さ, 向聴数) -> 指標
    view2 = defaultdict(lambda: defaultdict(Rate))   # (半分, N, 強さ, 場面) -> 指標
    for r in recs:
        g, tier, sh = r["g"], r["tier"], str(r["sh_before"])
        uk_best, win_best = sets(r)
        split = not r["win_agree"]
        act = r["tile"]
        for key in ((tier, "全部"), (tier, sh)):
            m = view1[key]
            m["分かれた場面"].add(g, split)
            if split:
                m["受け入れ最大を切った"].add(g, r["is_best"])
                m["和了確率最大を切った"].add(g, r["is_best_win"])
                m["どちらでもない"].add(g, not (r["is_best"] or r["is_best_win"]))
        for n in WINDOWS:
            rule = rule_choice(r["wopts"], n)
            for h in (half(g), "全部"):
                for scene in (("分かれた場面",) if split else ()) + ("全部",):
                    m = view2[(h, n, tier, scene)]
                    m["決まりどおりに切った"].add(g, act in rule)
                    m["受け入れ最大を切った"].add(g, r["is_best"])
                    m["決まりが和了確率最大に当たる"].add(g, bool(rule & win_best))
                    m["決まりが受け入れ最大と同じ"].add(g, bool(rule & uk_best))
    return view1, view2


def examples(recs, n_rule, limit=6):
    """上位ボットが、分かれた場面で和了確率最大の牌を切り、決まりもそれを選ぶ例（何切る問題の形）。"""
    out = []
    for r in recs:
        if r["tier"] != "top" or r["win_agree"] or not r["is_best_win"] or "hand_w" not in r:
            continue
        rule = rule_choice(r["wopts"], n_rule)
        if r["tile"] not in rule:
            continue
        uk_best, win_best = sets(r)
        info = {o[0]: o for o in r["wopts"]}
        out.append({"hand": r["hand_w"], "turn": r["turn"], "sh": r["sh_before"],
                    "uk_best": [f"{tile_name(t)}（受け入れ{info[t][1]}・良形{info[t][3]}・和了{100 * info[t][2]:.1f}%）"
                                for t in sorted(uk_best)],
                    "win_best": [f"{tile_name(t)}（受け入れ{info[t][1]}・良形{info[t][3]}・和了{100 * info[t][2]:.1f}%）"
                                 for t in sorted(win_best)],
                    "cut": tile_name(r["tile"]), "k": r["wk"]})
    out.sort(key=lambda x: (x["sh"], x["hand"]))
    step = max(1, len(out) // limit)
    return out[::step][:limit]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "tile_efficiency")
    args = ap.parse_args(argv)
    recs = load(args.out / "decisions.jsonl.gz")
    if not recs:
        raise SystemExit("和了確率を計算した場面がありません（analyze.py に --win-extra を付けてください）")
    view1, view2 = summarize(recs)
    res1 = {f"{t}|{s}": {m: x.result() for m, x in ms.items()} for (t, s), ms in view1.items()}
    res2 = {f"{h}|{n}|{t}|{s}": {m: x.result() for m, x in ms.items()} for (h, n, t, s), ms in view2.items()}

    # N は半分 A の上位ボットの「分かれた場面で決まりどおりに切った割合」で選び、半分 B で確かめる
    def score(h, n):
        x = view2.get((h, n, "top", "分かれた場面"))
        return x["決まりどおりに切った"].result().get("p", 0.0) if x else 0.0
    n_best = max(WINDOWS, key=lambda n: (score("A", n), -n))
    ex = examples(recs, n_best)

    lines = ["## 観点1: 2つの物差しで判断が分かれた場面で、どちらを切ったか（他家の立直なし）", "",
             "| 強さ | 向聴数 | 場面数 | 分かれた割合 | 分かれた場面数 | 受け入れ最大を切った | 和了確率最大を切った | どちらでもない |",
             "|---|---|---:|---|---:|---|---|---|"]
    for (t, s), ms in sorted(view1.items()):
        r = {m: x.result() for m, x in ms.items()}
        nsplit = r.get("受け入れ最大を切った", {}).get("n", 0)
        lines.append(f"| {t} | {s} | {r['分かれた場面']['n']} | {fmt(r['分かれた場面'])} | {nsplit} | "
                     f"{fmt(r.get('受け入れ最大を切った'))} | {fmt(r.get('和了確率最大を切った'))} | {fmt(r.get('どちらでもない'))} |")
    lines += ["", f"## 観点2: 「受け入れの差が N 枚以内なら、良形の受け入れが多いほうを切る」という決まり", "",
              f"N は対局の半分 A で選び（N = {n_best}）、もう半分 B で確かめます。", "",
              "| 半分 | N | 強さ | 場面 | 場面数 | 決まりどおりに切った | 受け入れ最大を切った | 決まりが和了確率最大に当たる | 決まりが受け入れ最大と同じ |",
              "|---|---:|---|---|---:|---|---|---|---|"]
    for (h, n, t, s), ms in sorted(view2.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3])):
        if h == "全部" and n != n_best:
            continue
        r = {m: x.result() for m, x in ms.items()}
        lines.append(f"| {h} | {n} | {t} | {s} | {r['決まりどおりに切った']['n']} | {fmt(r['決まりどおりに切った'])} | "
                     f"{fmt(r['受け入れ最大を切った'])} | {fmt(r['決まりが和了確率最大に当たる'])} | "
                     f"{fmt(r['決まりが受け入れ最大と同じ'])} |")
    if ex:
        lines += ["", f"## 何切る問題の例（上位ボットが和了確率最大の牌を切り、N = {n_best} の決まりも同じ牌を選んだ場面）", "",
                  "| 手牌（14枚） | 巡目 | 向聴数 | 受け入れ最大 | 和了確率最大（k枚以内） | 実際に切った牌 |", "|---|---|---|---|---|---|"]
        for x in ex:
            lines.append(f"| {x['hand']} | {x['turn']} | {x['sh']} | {' '.join(x['uk_best'])} | "
                         f"{' '.join(x['win_best'])}（k={x['k']}） | {x['cut']} |")
    (args.out / "win_rules.json").write_text(json.dumps({"view1": res1, "view2": res2, "n_best": n_best, "examples": ex},
                                                        ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "win_rules.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
