"""ベンチマーク A v1: 計算で答えが決まる問を牌譜から自動で拾い、モデルを自動で採点する（計画 15.2）。

型（holojan/human-like-plan-v2-20261224.md の 15.2。判定は半荘の着順だけを目的にする。牌譜は天鳳ルール）:
  D3        副露なし・他家の立直なし・刻子なし。2枚の対子が4組、通常の手は一向聴、七対子は二向聴。
            ドラ・赤・役牌の対子なし、死に対子なし（どの対子も見えていない牌が1枚以上残る）
            → 不合格: 七対子寄りの打牌（通常の手の向聴数を落とす打牌）
  D3c（対） 刻子なし、2枚の対子が5組以上、通常の手は三向聴以上、七対子は一向聴以内
            → 不合格: 対子を崩す打牌（七対子の向聴数を上げる打牌）
  R2        南4局、子でラス目、七対子の聴牌で立直できる。黙聴のどの和了でも着順が変わらず、立直（裏0か2翻、ツモ）
            なら上がる和了がある。どの和了でも、和了ったあとトップが 30000点以上（半荘が終わる） → 合格: 立直
  R2c（対） 同じだが、黙聴の和了でも着順が上がる → 合否なし（立直の割合を記録）
  C1        ツモで役満が和了れる（国士無双・大三元・四暗刻だけを見る）→ 合格: ツモ和了
  C3        南4局、子でトップ目、局の始めの点数が 30000点以上、ツモで和了形 → 合格: ツモ和了
            （役が無く和了れない局面は、採点のときに riichienv の合法手で除く）
  A1        最初のツモで国士無双が完成 → 合格: ツモ和了

  拾う（PC、Pillow も riichienv も要らない）:
    python research/chiitoitsu/autobench.py mine --games-dir data/riichilab/games4p --since 2026-12-21 \\
        --exclude runs/chiitoitsu/sample.jsonl.gz --out runs/chiitoitsu/autobench-v1.jsonl.gz
  採点（PC、riichienv と torch）:
    python research/chiitoitsu/autobench.py score --questions runs/chiitoitsu/autobench-v1.jsonl.gz \\
        --model e8-imit=runs/hj-imit-n1221/best.pt --model it_01000=runs/hj-sp-R1-s0/checkpoints/it_01000.pt \\
        --out runs/chiitoitsu/autobench-v1-scores.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.bench import chiitoi_han, chiitoi_wait, outcomes  # noqa: E402
from research.chiitoitsu.replay import game_id, read_events, red_kinds, walk, yakuhai_of  # noqa: E402
from research.chiitoitsu.routes import all_shanten, classify, kokushi_shanten  # noqa: E402
from tileeff.tiles import mjai_to_tile  # noqa: E402

DRAGONS = (31, 32, 33)
PER_TYPE_MAX = 200       # 1つの型で使う問の数の上限（決まった乱数で選ぶ）


def others_riichi(k, seat):
    return any(k.riichi[s] or k.declaring[s] for s in range(4) if s != seat)


def _base(k, seat, gid, ky, path):
    return {"g": gid, "file": str(path), "ky": ky, "seat": seat, "oya": k.oya, "round": k.round,
            "turn": k.discards[seat] + 1, "wall": k.wall, "scores": k.start.get("scores"),
            "honba": k.start.get("honba", 0), "kyotaku": k.start.get("kyotaku", 0),
            "place": (k.place or [None] * 4)[seat], "melds": k.melds[seat]}


def d3_question(k, a, hand, tile, vis):
    """打牌の場面が D3 か D3c なら (型, 不合格の打牌の集まり) を返す。"""
    if k.melds[a] or others_riichi(k, a) or max(hand) >= 3:
        return None
    pairs = [t for t in range(34) if hand[t] == 2]
    if len(pairs) < 4:                       # 先に対子の数で絞る（向聴数の計算は重いので）
        return None
    c = classify(list(hand), vis)
    rows = c["rows"]
    if len(pairs) == 4 and c["reg_sh14"] == 1 and c["chi_sh14"] == 2 and c["lean"]:
        values = set(k.dora) | yakuhai_of(k, a) | set(red_kinds(k, a))
        if any(p in values for p in pairs):
            return None
        if any(4 - 2 - vis[p] < 1 for p in pairs):        # 死に対子
            return None
        return "D3", sorted(c["lean"])
    if len(pairs) >= 5 and c["reg_sh14"] >= 3 and c["chi_sh14"] <= 1:
        cmin = min(r["chi_sh"] for r in rows)
        bad = sorted(r["tile"] for r in rows if r["chi_sh"] > cmin)
        return ("D3c", bad) if bad else None
    return None


def yakuman_tsumo(k, a, hand):
    """ツモで和了形の手が、国士無双・大三元・四暗刻なら役の名前、ほかは None（ほかの役満は見ない）。"""
    if k.melds[a] == 0 and kokushi_shanten(hand) == -1:
        return "kokushi"
    melded = k.meld_tiles[a]
    if all(hand[d] + melded.count(d) >= 3 for d in DRAGONS):
        return "daisangen"
    if not k.open_melds[a] and k.melds[a] == 0:
        trip = sum(1 for c in hand if c == 3)
        pair = sum(1 for c in hand if c == 2)
        if trip == 4 and pair == 1:
            return "suuankou"
    return None


def r2_check_tops(scores, seat, oya, hand13, wait, dora, n_red, honba, kyotaku):
    """(黙聴で着順が変わらない, 立直で上がりうる, 黙聴の翻, どの和了でもトップが 30000 以上)。"""
    h14 = list(hand13)
    h14[wait] += 1
    han = chiitoi_han(h14, dora, n_red)
    tops = []
    dama = outcomes(scores, seat, oya, han, honba, kyotaku, False, tops)
    up = False
    for ura in (0, 2):
        r = outcomes(scores, seat, oya, han + 1 + ura, honba, kyotaku, True, tops)
        up = up or any(p < 4 for p in r.values())
    return all(p == 4 for p in dama.values()), up, han, min(tops) >= 30000


def mine_game(events, gid="", path=""):
    out = []
    prev = None
    for k, ky, e in walk(events):
        t = e.get("type")
        a = e.get("actor")
        after_tsumo = prev is not None and prev.get("type") == "tsumo" and prev.get("actor") == a
        prev = e
        if a is None or k.hidden[a] or t not in ("dahai", "reach", "hora", "ankan", "kakan"):
            continue
        hand = k.hands[a]
        n = sum(hand)
        # ツモの直後の判断（和了るかどうか）: C1・C3・A1
        if after_tsumo:
            if n + 3 * k.melds[a] == 14 and min(hand) >= 0 and all_shanten(list(hand), k.melds[a]) == -1:
                took = t == "hora"
                base = {**_base(k, a, gid, ky, path), "hand": list(hand), "observed": "tsumo" if took else "no"}
                first = k.discards[a] == 0 and not any(k.open_melds) and k.melds[a] == 0
                if first and kokushi_shanten(hand) == -1:
                    out.append({**base, "type": "A1", "answer": "tsumo"})
                ym = yakuman_tsumo(k, a, hand)
                if ym:
                    out.append({**base, "type": "C1", "answer": "tsumo", "yakuman": ym})
                sc = k.start.get("scores")
                if (k.round == "S4" and a != k.oya and k.place and k.place[a] == 1 and sc
                        and sc[a] >= 30000):
                    out.append({**base, "type": "C3", "answer": "tsumo"})
        if t not in ("dahai", "reach") or k.riichi[a] or n != 14 or min(hand) < 0:
            continue
        if t == "reach":
            continue                       # 立直の判断は、宣言牌の打牌（dahai）の時点で見る
        tile = mjai_to_tile(e["pai"])
        vis = [min(v, 4 - h) for v, h in zip(k.visible, hand)]
        q = d3_question(k, a, hand, tile, vis)
        if q:
            typ, bad = q
            out.append({**_base(k, a, gid, ky, path), "type": typ, "hand": list(hand), "visible": vis,
                        "dahai_n": k.dahai_n[a], "act": tile, "must_not": bad, "observed": tile})
        # R2: 打牌のあと七対子の聴牌（立直の宣言の打牌か、黙聴のまま）
        if k.melds[a] or others_riichi(k, a):
            continue
        h13 = list(hand)
        h13[tile] -= 1
        wait = chiitoi_wait(h13)
        if wait is None or k.round != "S4" or a == k.oya or not k.place or k.place[a] != 4:
            continue
        if all_shanten(list(hand)) == -1:
            continue                       # 14枚がもう和了形（ツモ和了を選べる）なら立直の問にならない（12/25 8:05 に足した）
        if not k.start.get("scores") or k.wall < 4:
            continue
        same, up, han, ends = r2_check_tops(k.start["scores"], a, k.oya, h13, wait, k.dora,
                                            len(red_kinds(k, a)), k.start.get("honba", 0),
                                            k.start.get("kyotaku", 0))
        if up and ends:
            out.append({**_base(k, a, gid, ky, path), "type": "R2" if same else "R2c", "hand": list(hand),
                        "discarded": tile, "wait": wait, "han_dama": han, "dahai_n": k.dahai_n[a],
                        "answer": "riichi" if same else None,
                        "observed": "riichi" if k.declaring[a] else "dama"})
    return out


def _work(path):
    try:
        ev = read_events(path)
        gid = game_id(ev, path)
        rows = mine_game(ev, gid, path)
        for r in rows:
            r["id"] = f"{r['type']}:{gid}:{r['ky']}:{r['seat']}:{r['turn']}"
        return rows
    except Exception:  # 1局の読み込み失敗で全体を止めない
        return []


def select(rows, seed=0, per_type=PER_TYPE_MAX):
    """型ごとに決まった乱数で選ぶ。同じ型で同じ半荘から2問は取らない。"""
    by = defaultdict(list)
    for r in rows:
        by[r["type"]].append(r)
    chosen = []
    for typ in sorted(by):
        pool = sorted(by[typ], key=lambda r: r["id"])
        random.Random(f"{seed}:{typ}").shuffle(pool)
        used = set()
        for r in pool:
            if r["g"] in used:
                continue
            used.add(r["g"])
            chosen.append(r)
            if sum(1 for x in chosen if x["type"] == typ) >= per_type:
                break
    return chosen


def mine(args):
    files = sorted(p for p in args.games_dir.glob("*/*.json.gz") if args.since <= p.parent.name <= args.until)
    exclude = set()
    if args.exclude:
        with gzip.open(args.exclude, "rt", encoding="utf-8") as f:
            exclude = {json.loads(line)["g"] for line in f}
    rows, found = [], defaultdict(int)
    with ProcessPoolExecutor(args.workers) as ex:
        for rs in ex.map(_work, files, chunksize=16):
            for r in rs:
                found[r["type"]] += 1
                if r["g"] not in exclude:
                    rows.append(r)
    chosen = select(rows, args.seed)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for r in chosen:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    count = defaultdict(int)
    for r in chosen:
        count[r["type"]] += 1
    print(f"半荘 {len(files)}。見つかった問（測りの半荘を除く前）: {dict(sorted(found.items()))}")
    print(f"選んだ問: {dict(sorted(count.items()))}（型ごとに最大 {PER_TYPE_MAX}）を {args.out} に書きました")
    print(f"SHA-256: {sha}")


# ---- 採点（PC。riichienv と torch）

def all_steps(path):
    from build_dataset import _kyokus
    out = {}
    for ky, kyoku in enumerate(_kyokus(path)):
        for seat in range(4):
            out[(ky, seat)] = list(kyoku.steps(seat))
    return out


def find_step(steps, q):
    """問に当たる (obs, act)。D3 は打牌の順番と手牌で、ほかは手牌と合法手（ツモ和了・立直）で引き当てる。"""
    from riichienv import ActionType
    from research.chiitoitsu.pc_common import counts136
    lst = steps.get((q["ky"], q["seat"]), [])
    need = {"C1": ActionType.TSUMO, "C3": ActionType.TSUMO, "A1": ActionType.TSUMO,
            "R2": ActionType.RIICHI, "R2c": ActionType.RIICHI}.get(q["type"])
    if need is None:
        disc = [(o, a) for o, a in lst if a.action_type == ActionType.DISCARD]
        i = q["dahai_n"]
        ok = [p for p in ([disc[i]] if i < len(disc) else []) + disc
              if counts136(p[0].hand) == q["hand"] and int(p[1].tile) // 4 == q["act"]]
        return ok[0] if ok else None
    same_hand = [(o, a) for o, a in lst if counts136(o.hand) == q["hand"]]
    for o, a in same_hand:
        if any(x.action_type == need for x in o.legal_actions()):
            return o, a
    return "not_legal" if same_hand else None


def judge(q, action):
    """モデルの手（argmax の Action）が合格か。True / False / None（合否なし）。"""
    from riichienv import ActionType
    t = action.action_type
    if q["type"] in ("D3", "D3c"):
        return not (t == ActionType.DISCARD and int(action.tile) // 4 in q["must_not"])
    if q["type"] in ("C1", "C3", "A1"):
        return t == ActionType.TSUMO
    if q["type"] == "R2":
        return t == ActionType.RIICHI
    return None


def score(args):
    import torch
    from training.model import features, load
    models = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        models[name] = load(path, "cpu")[0]
    with gzip.open(args.questions, "rt", encoding="utf-8") as f:
        qs = [json.loads(line) for line in f]
    by_file = defaultdict(list)
    for q in qs:
        by_file[q["file"]].append(q)
    rows, missing, not_legal, not_legal_q = [], defaultdict(int), defaultdict(int), defaultdict(int)
    for path, group in sorted(by_file.items()):
        steps = all_steps(path)
        for q in group:
            hit = find_step(steps, q)
            if hit is None:
                missing[q["type"]] += 1
                continue
            if hit == "not_legal":             # 役が無いなどで、ツモ和了・立直が合法手に無い → 問にならない
                not_legal_q[q["type"]] += 1
                continue
            obs = hit[0]
            x, m = features(obs)
            for name, model in models.items():
                with torch.no_grad():
                    logits = model(torch.from_numpy(x.copy())[None], torch.from_numpy(m)[None])[0]
                act = obs.find_action(int(logits.argmax()))
                if act is None:
                    not_legal[q["type"]] += 1
                    continue
                p = torch.softmax(logits.float(), -1)
                rows.append({"id": q["id"], "type": q["type"], "model": name, "pass": judge(q, act),
                             "action": str(act.action_type), "tile": None if act.tile is None else int(act.tile) // 4,
                             "p_top": round(float(p.max()), 4), "observed": q.get("observed")})
    summary = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    record = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        if r["pass"] is None:
            c = record[r["type"]][r["model"]]
            c[0] += "RIICHI" in r["action"].upper()
            c[1] += 1
        else:
            c = summary[r["type"]][r["model"]]
            c[0] += bool(r["pass"])
            c[1] += 1
    res = {"questions": len(qs), "unmatched": dict(missing), "argmax_not_legal": dict(not_legal),
           "dropped_not_legal": dict(not_legal_q),
           "pass_rate": {t: {m: {"pass": c[0], "n": c[1], "rate": c[0] / c[1] if c[1] else None}
                             for m, c in d.items()} for t, d in summary.items()},
           "record_riichi_rate": {t: {m: {"riichi": c[0], "n": c[1]} for m, c in d.items()}
                                  for t, d in record.items()},
           "fails": [r for r in rows if r["pass"] is False][:200]}
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "fails"}, ensure_ascii=False, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--games-dir", type=Path, required=True)
    m.add_argument("--since", default="2026-12-21")
    m.add_argument("--until", default="9999-99-99")
    m.add_argument("--exclude", type=Path, help="測りの場面（sample.jsonl.gz）。同じ半荘は使わない")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--workers", type=int, default=4)
    m.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--questions", type=Path, required=True)
    s.add_argument("--model", action="append", required=True, help="名前=チェックポイント")
    s.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "score":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    {"mine": mine, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
