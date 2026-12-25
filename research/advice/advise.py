"""打牌の相談 v0a（深読み無し）。計画: 共有フォルダの holojan/advice-feature-plan-20261225.md。

  局面を選ぶ（PC でもクラウドでも。riichienv も torch も要らない）:
    python research/advice/advise.py pick --games-dir data/riichilab/games4p --since 2026-12-21 \\
        --exclude runs/chiitoitsu/sample.jsonl.gz --exclude runs/chiitoitsu/autobench-v1.jsonl.gz \\
        --out-dir runs/advice
      → runs/advice/tune.jsonl.gz（直しの組 100）と test.jsonl.gz（試験の組 300）。半荘ごとに分ける。

  相談の文を作る（PC。riichienv と torch。学習も重みの変更もしない）:
    python research/advice/advise.py run --positions runs/advice/tune.jsonl.gz --tune \\
        --main it_01000=runs/hj-sp-R1-s0/checkpoints/it_01000.pt --sub e8-imit=runs/hj-imit-n1221/best.pt \\
        --out runs/advice/tune-out.jsonl.gz
      （--tune で c1 の線＝直しの組の差の下から3割を runs/advice/threshold.json に書く）
    python research/advice/advise.py run --positions runs/advice/test.jsonl.gz --threshold-file runs/advice/threshold.json \\
        --main ... --sub ... --out runs/advice/test-out.jsonl.gz

  M0（前後の比べ）: ベンチマーク A v1 の打牌の問（D3・D3c）で、相談の1位が autobench の argmax と同じか
    python research/advice/advise.py m0 --questions runs/chiitoitsu/autobench-v1.jsonl.gz --main it_01000=... --sub e8-imit=...

  M4 の用紙（riichienv も torch も要らない）: 試験の組の出力から10局面を選び、確かめの用紙を作る
    python research/advice/advise.py m4 --outputs runs/advice/test-out.jsonl.gz --positions runs/advice/test.jsonl.gz \\
        --out runs/advice/m4-sheet.md
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.advice.confidence import assess, threshold_from  # noqa: E402
from research.advice.explain import DISCLAIMER, TEXT_LIMIT, check_text, render  # noqa: E402
from research.advice.facts import facts_for  # noqa: E402
from research.advice.position import NeedInfo, positions_in_game, shape_report, validate  # noqa: E402
from research.chiitoitsu.replay import game_id, read_events  # noqa: E402

N_TUNE, N_TEST = 100, 300
RIICHI_SHARE = 0.3       # 立直がかかっている局面を3割以上入れる（危険度の文を確かめるため）
TUNE_GAME_SHARE = 0.25   # 半荘の 1/4 を直しの組に


def _read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def under_riichi(pos):
    return any(pos["riichi"][s] for s in range(4) if s != pos["seat"])


def choose(rows, n, seed, label):
    """立直がかかっている局面を3割以上、1半荘から1局面まで、決まった乱数で選ぶ。"""
    rnd = random.Random(f"{seed}:{label}")
    by_game = defaultdict(list)
    for r in rows:
        by_game[r["g"]].append(r)
    games = sorted(by_game)
    rnd.shuffle(games)
    need_r = math.ceil(n * RIICHI_SHARE)
    picked, used = [], set()
    for want_riichi, quota in ((True, need_r), (None, n)):
        for g in games:
            if len(picked) >= quota or g in used:
                continue
            pool = [r for r in by_game[g] if want_riichi is None or under_riichi(r["position"]) == want_riichi]
            if pool:
                picked.append(rnd.choice(sorted(pool, key=lambda r: (r["ky"], r["seat"], r["dahai_n"]))))
                used.add(g)
    return picked


def pick(args):
    files = sorted(p for p in args.games_dir.glob("*/*.json.gz") if args.since <= p.parent.name <= args.until)
    exclude = set()
    for ex in args.exclude or []:
        exclude |= {r["g"] for r in _read_jsonl(ex)}
    rows = []
    for p in files:
        try:
            ev = read_events(p)
        except Exception as e:  # 読めない半荘は数えて飛ばす
            print(f"読めない半荘: {p}（{e}）")
            continue
        gid = game_id(ev, p)
        if gid in exclude:
            continue
        for r in positions_in_game(ev, p, gid):
            if sum(1 for c in r["position"]["hand"] if c) >= 2 and r["position"]["scores"]:
                rows.append(r)
    games = sorted({r["g"] for r in rows})
    random.Random(f"{args.seed}:split").shuffle(games)
    tune_g = set(games[:int(len(games) * TUNE_GAME_SHARE)])
    tune = choose([r for r in rows if r["g"] in tune_g], N_TUNE, args.seed, "tune")
    test = choose([r for r in rows if r["g"] not in tune_g], N_TEST, args.seed, "test")
    assert not ({r["g"] for r in tune} & {r["g"] for r in test})
    _write_jsonl(args.out_dir / "tune.jsonl.gz", tune)
    _write_jsonl(args.out_dir / "test.jsonl.gz", test)
    for name, rs in (("直しの組", tune), ("試験の組", test)):
        nr = sum(under_riichi(r["position"]) for r in rs)
        print(f"{name}: {len(rs)} 局面（立直がかかっている {nr}）、半荘 {len({r['g'] for r in rs})}")
    print(f"半荘 {len(files)}（除いた半荘 {len(exclude)} を含む）、候補の局面 {len(rows)}")


# ---- PC（riichienv と torch）

def load_models(specs):
    from training.model import load
    out = []
    for spec in specs:
        name, _, path = spec.partition("=")
        out.append((name, load(path, "cpu")[0]))
    return out


def discard_logits(obs, model):
    """(合法の打牌の [(牌の種類, ロジット)] 大きい順, argmax が打牌でなければその手の名前)。"""
    import torch
    from riichienv import ActionType
    from training.model import features
    x, m = features(obs)
    with torch.no_grad():
        logits = model(torch.from_numpy(x.copy())[None], torch.from_numpy(m)[None])[0].float()
    best = {}
    for i in [int(i) for i in m.nonzero()[0]]:
        a = obs.find_action(i)
        if a is not None and a.action_type == ActionType.DISCARD:
            t = int(a.tile) // 4
            best[t] = max(best.get(t, -math.inf), float(logits[i]))
    top = obs.find_action(int(logits.argmax()))
    other = None
    if top is not None and top.action_type != ActionType.DISCARD:
        s = str(top.action_type).upper()
        other = "立直" if "RIICHI" in s else "和了" if ("TSUMO" in s or "RON" in s) else "槓" if "KAN" in s else s
    return sorted(best.items(), key=lambda kv: -kv[1]), other


def softmax_of(ranked):
    mx = ranked[0][1]
    ex = {t: math.exp(v - mx) for t, v in ranked}
    z = sum(ex.values())
    return {t: v / z for t, v in ex.items()}


def find_obs(steps, row):
    from research.chiitoitsu.pc_common import find_obs as _find
    rec = {"ky": row["ky"], "seat": row["seat"], "dahai_n": row["dahai_n"], "hand": row["position"]["hand"],
           "act": row["observed"]}
    return _find(steps, rec)


def advise_one(row, obs, models, threshold):
    pos = validate(row["position"])
    facts = facts_for(pos)
    (main_name, main), (_, sub) = models
    main_ranked, other = discard_logits(obs, main)
    sub_ranked, _ = discard_logits(obs, sub)
    if set(t for t, _ in main_ranked) - set(facts):
        raise RuntimeError("合法の打牌が事実の表に無い（局面の表と riichienv の手牌が違う）")
    probs = softmax_of(main_ranked)
    conf = assess(pos, facts, main_ranked, sub_ranked, threshold)
    text, meta = render(pos, facts, main_ranked, probs, conf, main_name, other)
    bad = check_text(text, pos, facts, meta["candidates"])
    return {"id": f"{row['g']}:{row['ky']}:{row['seat']}:{row['dahai_n']}", "g": row["g"],
            "observed": row["observed"], "main_top": main_ranked[0][0], "sub_top": sub_ranked[0][0] if sub_ranked else None,
            "main_ranked": main_ranked[:5], "overall_non_discard": other, "conf": conf, "candidates": meta["candidates"],
            "body_chars": meta["body_chars"], "check_errors": bad, "disclaimer_ok": all(d in text for d in DISCLAIMER),
            "under_riichi": under_riichi(pos), "facts": {str(t): f for t, f in facts.items() if t in meta["candidates"]},
            "text": text}


def run(args):
    from research.chiitoitsu.pc_common import discard_steps
    rows = _read_jsonl(args.positions)
    shape_report(rows)
    models = load_models([args.main, args.sub])
    threshold = None
    if args.threshold_file:
        threshold = json.loads(args.threshold_file.read_text(encoding="utf-8"))["threshold"]
    by_file = defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)
    out, missing, errors = [], 0, []
    for path, group in sorted(by_file.items()):
        steps = discard_steps(path)
        for r in group:
            obs = find_obs(steps, r)
            if obs is None:
                missing += 1
                continue
            try:
                out.append(advise_one(r, obs[0], models, threshold))
            except (NeedInfo, RuntimeError) as e:
                errors.append(f"{r['g']}:{r['ky']}:{r['seat']}:{r['dahai_n']} {e}")
    if args.tune:
        th = threshold_from([o["conf"]["margin"] for o in out], args.quantile)
        args.threshold_file = args.threshold_file or args.out.parent / "threshold.json"
        args.threshold_file.write_text(json.dumps({"threshold": th, "quantile": args.quantile, "n": len(out),
                                                   "from": str(args.positions)}, indent=1), encoding="utf-8")
        for o in out:      # 直しの組にも同じ線で印を付け直す（記録用）
            o["conf"]["threshold"] = th
            o["conf"]["hesitate"] = o["conf"]["margin"] is not None and o["conf"]["margin"] < th
        print(f"c1 の線（直しの組の下から {args.quantile:.0%}）: {th:.4f} を {args.threshold_file} に書きました")
    _write_jsonl(args.out, out)
    n = len(out)
    cnt = Counter()
    for o in out:
        cnt["m1_bad"] += bool(o["check_errors"])
        cnt["m3_within"] += o["body_chars"] <= TEXT_LIMIT
        cnt["disclaimer_missing"] += not o["disclaimer_ok"]
        cnt["hesitate"] += bool(o["conf"]["hesitate"])
        cnt["split"] += o["conf"]["split"]
        cnt["unexplained"] += o["conf"]["unexplained"]
        cnt["top_eq_observed"] += o["main_top"] == o["observed"]
        cnt["non_discard_top"] += o["overall_non_discard"] is not None
    summary = {"positions": len(rows), "advised": n, "unmatched": missing, "errors": len(errors),
               "M1_text_fact_mismatch": cnt["m1_bad"], "M3_within_200_chars": cnt["m3_within"],
               "disclaimer_missing": cnt["disclaimer_missing"], "hesitate_mark": cnt["hesitate"],
               "c2_split": cnt["split"], "c4_unexplained": cnt["unexplained"],
               "record_top_equals_observed": cnt["top_eq_observed"], "record_argmax_not_discard": cnt["non_discard_top"],
               "error_examples": errors[:20],
               # M1 を外れたとき、PC で中身が見えるように食い違いと文を書き出す（12/25 の外れのあとに足した）
               "M1_examples": [{"id": o["id"], "errors": o["check_errors"], "text": o["text"]}
                               for o in out if o["check_errors"]][:10]}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    (args.out.parent / (args.out.name.split(".")[0] + "-summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    if cnt["m1_bad"] or cnt["disclaimer_missing"]:
        raise SystemExit("M1 か断り書きの線を外れました（0件のはず）。道具の誤りなので止めます。")


def m0(args):
    """ベンチマーク A v1 の D3・D3c の問で、相談の1位（合法の打牌だけの最大）が autobench と同じ argmax か。"""
    import torch
    from research.chiitoitsu.autobench import all_steps, find_step
    from training.model import features
    qs = [q for q in _read_jsonl(args.questions) if q["type"] in ("D3", "D3c")]
    print(f"M0 の問: {len(qs)}（D3・D3c だけ）。型ごと: {dict(Counter(q['type'] for q in qs))}")
    models = load_models([args.main, args.sub])
    by_file = defaultdict(list)
    for q in qs:
        by_file[q["file"]].append(q)
    res = Counter()
    diffs, not_discard = [], []
    for path, group in sorted(by_file.items()):
        steps = all_steps(path)
        for q in group:
            hit = find_step(steps, q)
            if hit is None or hit == "not_legal":
                res["unmatched"] += 1
                continue
            obs = hit[0]
            x, m = features(obs)
            for name, model in models:
                with torch.no_grad():
                    logits = model(torch.from_numpy(x.copy())[None], torch.from_numpy(m)[None])[0]
                act = obs.find_action(int(logits.argmax()))
                ranked, other = discard_logits(obs, model)
                if other is not None:
                    res[f"{name}:argmax_not_discard"] += 1
                    not_discard.append({"id": q["id"], "model": name, "argmax": other, "type": q["type"]})
                    continue
                same = int(act.tile) // 4 == ranked[0][0]
                res[f"{name}:same" if same else f"{name}:diff"] += 1
                if not same:
                    diffs.append(q["id"])
    print(json.dumps(dict(res), ensure_ascii=False, indent=1))
    if not_discard:   # 線では別に数える（打牌の比べから外す）。どの問かを書き出して見られるようにする
        print("argmax が打牌でない問: " + json.dumps(not_discard, ensure_ascii=False))
    if any(k.endswith(":diff") for k in res):
        raise SystemExit(f"M0: 相談の1位が autobench の argmax と違う問があります（{diffs[:10]}）。止めます。")


def hand_text(pos):
    from research.advice.facts import name
    tiles = [name(t) for t in range(34) for _ in range(pos["hand"][t])]
    rid = {4: "5萬", 13: "5筒", 22: "5索"}
    reds = "、赤: " + "・".join(rid[r] for r in pos["reds"]) if pos["reds"] else ""
    return " ".join(tiles) + reds


def board_text(pos):
    from research.advice.facts import SEAT_JA, name
    rnd = {"E": "東", "S": "南", "W": "西"}.get(pos["round"][0], pos["round"][0]) + pos["round"][1:] + "局"
    lines = [f"- 局: {rnd}、{pos['turn']}巡目、親は{'自分' if pos['oya'] == pos['seat'] else SEAT_JA[(pos['oya'] - pos['seat']) % 4]}",
             f"- 点数（局の始め）: 自分 {pos['scores'][pos['seat']]}、"
             + "、".join(f"{SEAT_JA[(s - pos['seat']) % 4]} {pos['scores'][s]}" for s in range(4) if s != pos["seat"]),
             f"- 手牌: {hand_text(pos)}",
             f"- ドラ: {'・'.join(name(d) for d in pos['dora'])}"]
    if pos["melds"]:
        lines.append(f"- 自分の副露: {'・'.join(name(t) for t in pos['meld_tiles'])}")
    for s in range(4):
        if s != pos["seat"] and pos["riichi"][s]:
            riv = " ".join(("［" + name(t) + "］") if d else name(t) for t, d in pos["rivers"][s])
            lines.append(f"- {SEAT_JA[(s - pos['seat']) % 4]}が立直（河、［ ］は宣言牌）: {riv}")
    return "\n".join(lines)


def m4(args):
    """試験の組の出力から、迷う印の有る無し5局面ずつ（種0）を選び、確かめの用紙（Markdown）を作る（計画 5. の M4）。"""
    outs = _read_jsonl(args.outputs)
    poss = {f"{r['g']}:{r['ky']}:{r['seat']}:{r['dahai_n']}": r["position"] for r in _read_jsonl(args.positions)}
    missing = [o["id"] for o in outs if o["id"] not in poss]
    print(f"出力 {len(outs)} 件、局面 {len(poss)} 件。局面が見つからない出力 {len(missing)} 件")
    if missing:
        raise SystemExit("出力と局面の組が合いません。止めます（loops.md の決まり1）。")
    rnd = random.Random(f"{args.seed}:m4")
    chosen = []
    for flag in (True, False):
        pool = sorted((o for o in outs if bool(o["conf"]["hesitate"]) == flag), key=lambda o: o["id"])
        rnd.shuffle(pool)
        chosen += pool[:args.per_group]
    rnd.shuffle(chosen)
    # 記録: c4（説明できない）の内わけ。事実に違いが全く無いのか、2位に有利な事実だけがあるのか
    c4 = Counter()
    for o in outs:
        if o["conf"]["unexplained"]:
            c4["違いが無い" if not any(v for v in o["conf"]["favors"].values()) else "2位に有利な事実だけ"] += 1
    md = ["# 打牌の相談 v0a の確かめ（M4、10局面・30分まで）", "",
          "問を解くのではなく、AI の説明の文を読んで、2つだけ答えてください。",
          "- 問1「理由の文（計算で分かる違い）は分かるか」: A 分かる／B ずれている／C 分からない",
          "- 問2「自信の表示と、その理由は納得できるか」: A 納得できる／B ずれている／C 分からない",
          "B のときは、どこがずれているかを一言書いてもらえると直しやすいです。", ""]
    for i, o in enumerate(chosen, 1):
        md += [f"## {i}", "", board_text(poss[o["id"]]), "", "```", o["text"], "```", "",
               "- 問1: A / B / C", "- 問2: A / B / C", ""]
    args.out.write_text("\n".join(md), encoding="utf-8")
    key = [{"no": i, "id": o["id"], "hesitate": o["conf"]["hesitate"]} for i, o in enumerate(chosen, 1)]
    (args.out.parent / (args.out.stem + "-key.json")).write_text(json.dumps(key, ensure_ascii=False, indent=1),
                                                                  encoding="utf-8")
    print(f"用紙を {args.out} に書きました（迷う印あり {sum(k['hesitate'] for k in key)}、なし "
          f"{sum(not k['hesitate'] for k in key)}）")
    print(f"記録: c4 の内わけ {dict(c4)}（全 {len(outs)} 件のうち）")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--games-dir", type=Path, required=True)
    p.add_argument("--since", default="2026-12-21")
    p.add_argument("--until", default="9999-99-99")
    p.add_argument("--exclude", type=Path, action="append", help="同じ半荘を使わない記録（sample・autobench の問）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--positions", type=Path, required=True)
    r.add_argument("--main", required=True, help="名前=チェックポイント（主のモデル。決定: it_01000）")
    r.add_argument("--sub", required=True, help="名前=チェックポイント（割れの確かめ。e8-imit）")
    r.add_argument("--tune", action="store_true", help="c1 の線を決めて書く（直しの組だけで使う）")
    r.add_argument("--quantile", type=float, default=0.3)
    r.add_argument("--threshold-file", type=Path)
    r.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("m0")
    q.add_argument("--questions", type=Path, required=True)
    q.add_argument("--main", required=True)
    q.add_argument("--sub", required=True)
    w = sub.add_parser("m4")
    w.add_argument("--outputs", type=Path, required=True, help="試験の組の run の出力（test-out.jsonl.gz）")
    w.add_argument("--positions", type=Path, required=True, help="試験の組の局面（test.jsonl.gz）")
    w.add_argument("--per-group", type=int, default=5)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd in ("run", "m0"):
        sys.path.insert(0, str(ROOT / "tools"))
    if args.cmd == "run" and not args.tune and not args.threshold_file:
        ap.error("試験の組は --threshold-file（直しの組で決めた線）が要ります")
    {"pick": pick, "run": run, "m0": m0, "m4": m4}[args.cmd](args)


if __name__ == "__main__":
    main()
