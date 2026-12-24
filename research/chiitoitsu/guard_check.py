"""R2 の決まりの層の確かめ（holojan/r2-guard-plan-20261225.md の段2・段3・段4・段5 の集計）。学習もモデルも使わない。

  段2: python research/chiitoitsu/guard_check.py logs --games-dir data/riichilab/games4p --since 2026-12-21 \\
           --out runs/chiitoitsu/guard-logs.json
       牌譜の全部の打牌の判断に決まりを当てる。打ち手から見えるイベントだけ（他家の手は伏せる）を SeatState に
       積み上げた入力と、牌譜の全部から作った入力の両方で計算し、動いた場面を比べる。自動の問の R2 の全数
       （副露なし・他家の立直なしの場面）が、見えるイベントの側で全部動いたか、それ以外で動いた理由も数える。
  段3・4: python research/chiitoitsu/guard_check.py sets --sample runs/chiitoitsu/sample.jsonl.gz \\
           --questions runs/chiitoitsu/autobench-v2.jsonl.gz --out runs/chiitoitsu/guard-sets.json
       決まりの層はモデルの手を、動いた場面でしか変えない。だから「手が変わった数」は「層が動いた数」と同じになる。
       測りの場面、自動の問の各型、R2 の場面の条件を1つだけ外した場面で、層が動いた数を数える。
  段5: python research/chiitoitsu/guard_check.py duplog --log runs/chiitoitsu/guard-dup.log
       打ち比べのあいだに R2_GUARD_LOG に書かれた記録（動いた回数・合法手に見つからなかった回数・点数の突き合わせ）を数える。
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.guard import SeatState, r2_candidates  # noqa: E402
from research.chiitoitsu.replay import game_id, read_events, red_kinds, walk  # noqa: E402


def masked(e, seat):
    """席 seat から見えるイベント（他家の配牌とツモを伏せる）。"""
    t = e.get("type")
    if t == "start_kyoku":
        return {**e, "tehais": [th if s == seat else ["?"] * len(th) for s, th in enumerate(e["tehais"])]}
    if t == "tsumo" and e.get("actor") != seat:
        return {**e, "pai": "?"}
    return e


def check_game(events, gid=""):
    out = Counter()
    fired = []
    states = [SeatState() for _ in range(4)]
    adj = [0] * 4
    kyotaku = 0
    for k, ky, e in walk(events):
        t = e.get("type")
        a = e.get("actor")
        if t == "start_kyoku":
            adj = [0] * 4
            kyotaku = e.get("kyotaku", 0)
        if t == "dahai" and a is not None and not k.hidden[a] and not k.riichi[a] and sum(k.hands[a]) == 14 \
                and k.round == "S4" and a != k.oya and k.start.get("scores"):
            out["decisions_s4_ko"] += 1
            hand = list(k.hands[a])
            vis = [min(v, 4 - h) for v, h in zip(k.visible, hand)]
            reds = red_kinds(k, a)
            sc = [x - d for x, d in zip(k.start["scores"], adj)]
            log_c = r2_candidates(hand, reds, sc, a, k.oya, k.round, k.start.get("honba", 0), kyotaku,
                                  sorted(set(k.dora)), vis, k.wall)
            snap = states[a].snapshot(a)
            view_c = []
            if snap:
                vv = [min(v, 4 - h) for v, h in zip(snap["visible"], hand)]
                view_c = r2_candidates(hand, reds, snap["scores"], a, snap["oya"], snap["round"], snap["honba"],
                                       snap["kyotaku"], snap["dora"], vv, snap["wall"])
            if [c["discard"] for c in log_c] != [c["discard"] for c in view_c]:
                out["log_view_mismatch"] += 1
            others_r = any(k.riichi[s] or k.declaring[s] for s in range(4) if s != a)
            # 自動の問の R2 と同じ条件（副露なし・他家の立直なし・局の始めの点数）
            in_r2 = (not k.melds[a] and not others_r and bool(r2_candidates(
                hand, reds, list(k.start["scores"]), a, k.oya, k.round, k.start.get("honba", 0),
                k.start.get("kyotaku", 0), sorted(set(k.dora)), vis, k.wall)))
            if in_r2:
                out["r2_all"] += 1
                if not view_c:
                    out["r2_missed"] += 1
            if view_c:
                out["fired"] += 1
                out["fired_up_without_ura" if view_c[0]["up_without_ura"] else "fired_ura2_only"] += 1
                if not in_r2:
                    out["extra_others_riichi" if others_r else "extra_other"] += 1
                fired.append({"g": gid, "ky": ky, "seat": a, "declared": bool(k.declaring[a]),
                              "discard": view_c[0]["discard"], "up_without_ura": view_c[0]["up_without_ura"],
                              "others_riichi": others_r, "in_r2": in_r2})
        if t == "reach_accepted" and a is not None:
            adj[a] += 1000
            kyotaku += 1
        for s in range(4):
            states[s].feed([masked(e, s)])
    return out, fired


def _work(path):
    try:
        ev = read_events(path)
        return check_game(ev, game_id(ev, path))
    except Exception as ex:      # noqa: BLE001
        return Counter({"unreadable": 1, f"error:{type(ex).__name__}": 1}), []


def cmd_logs(args):
    files = sorted(p for p in Path(args.games_dir).glob("*/*.json.gz") if args.since <= p.parent.name <= args.until)
    total = Counter()
    fired = []
    with ProcessPoolExecutor(args.workers) as ex:
        for c, f in ex.map(_work, files, chunksize=64):
            total.update(c)
            fired.extend(f)
    res = {"files": len(files), **dict(total), "fired_examples": fired[:50],
           "lines": {"r2_missed==0": total["r2_missed"] == 0, "extra_other==0": total["extra_other"] == 0,
                     "log_view_mismatch==0": total["log_view_mismatch"] == 0}}
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "fired_examples"}, ensure_ascii=False, indent=1))


def _cands(r, scores=None, oya=None):
    return r2_candidates(r["hand"], r.get("reds", []), scores or list(r["scores"]), r["seat"],
                         r["oya"] if oya is None else oya, r["round"], r.get("honba", 0), r.get("kyotaku", 0),
                         r.get("dora", []), r.get("visible", [0] * 34), r.get("wall", 30))


def variants(r):
    """R2 の場面から、条件を1つだけ外した場面を作る: 親、ラスでない、トップが 30000 に届かない。"""
    a = r["seat"]
    sc = list(r["scores"])
    yield "dealer", sc, a
    order = sorted(range(4), key=lambda x: (-sc[x], x))
    third = order[2]
    s2 = list(sc)
    s2[a], s2[third] = sc[third] + 100, sc[a]          # 3着と入れ替え（同点にならないよう100点足す）
    yield "not_last", s2, r["oya"]
    s3 = [min(sc[x], 29900) if x != a else sc[x] for x in range(4)]   # ほかの3人を 29900点までに下げる（3着との差は同じ）
    if s3[third] == sc[third] and sorted(range(4), key=lambda x: (-s3[x], x))[3] == a and s3 != sc:
        yield "top_below_30000", s3, r["oya"]


def read_jsonl(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def cmd_sets(args):
    res = {}
    if args.sample:
        rows = [r for r in read_jsonl(args.sample) if r.get("scores")]
        res["sample"] = {"n": len(rows), "fired": sum(1 for r in rows if _cands(r))}
    qs = read_jsonl(args.questions)
    by = Counter()
    fired = Counter()
    for q in qs:
        by[q["type"]] += 1
        if q["type"].startswith(("D3", "C", "A", "R2")) and "hand" in q and sum(q["hand"]) == 14 and q.get("scores") \
                and not q.get("melds"):
            fired[q["type"]] += bool(_cands(q))
    res["questions"] = {t: {"n": by[t], "fired": fired[t]} for t in sorted(by)}
    var = Counter()
    var_fired = Counter()
    for q in qs:
        if q["type"] != "R2":
            continue
        for name, sc, oya in variants(q):
            var[name] += 1
            var_fired[name] += bool(_cands(q, sc, oya))
    res["variants"] = {n: {"n": var[n], "fired": var_fired[n]} for n in sorted(var)}
    others = {t: v for t, v in res["questions"].items() if t != "R2"}
    res["lines"] = {"sample_fired==0": res.get("sample", {}).get("fired", 0) == 0,
                    "other_types_fired==0": all(v["fired"] == 0 for v in others.values()),
                    "R2_all_fired": res["questions"].get("R2", {}).get("fired") == res["questions"].get("R2", {}).get("n"),
                    "variants_fired==0": all(v["fired"] == 0 for v in res["variants"].values())}
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


def cmd_duplog(args):
    c = Counter()
    for line in Path(args.log).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["type"] == "score_check":
            c["score_checks"] += 1
            c["score_checked"] += bool(r["checked"])
            c["score_mismatch"] += bool(r["checked"]) and not r["ok"]
        else:
            c[r["type"]] += 1
    res = {**dict(c), "lines": {"not_found==0": c["not_found"] == 0, "score_mismatch==0": c["score_mismatch"] == 0,
                                "score_checked>0": c["score_checked"] > 0}}
    print(json.dumps(res, ensure_ascii=False, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("logs")
    p.add_argument("--games-dir", required=True)
    p.add_argument("--since", default="2026-12-21")
    p.add_argument("--until", default="9999-99-99")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    p = sub.add_parser("sets")
    p.add_argument("--sample")
    p.add_argument("--questions", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("duplog")
    p.add_argument("--log", required=True)
    args = ap.parse_args(argv)
    {"logs": cmd_logs, "sets": cmd_sets, "duplog": cmd_duplog}[args.cmd](args)


if __name__ == "__main__":
    main()
