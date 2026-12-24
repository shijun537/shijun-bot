"""牌譜から、測りに使う打牌の場面を集める（標準ライブラリと tileeff だけ。riichienv は要りません）。

集める場面（計画 13.2・chiitoitsu-decisions 4.2(1)）:
  - 手本のボットの席の打牌の番だけ（--players-json で e8-imit の手本に選んだ打ち手。Miai 系・pxr は必ず外す）
  - 副露なし、対子が --min-pairs 組以上
  - 除く場面（守りや手の自由の無さで打牌が決まるため）:
      他家の立直中（宣言中を含む）、他家が2副露以上で終盤（自分の13回目以降の打牌）、
      自分の立直の宣言の打牌と立直後、打てる牌が1種類だけ
  - 1つの場面に、打牌ごとの通常の手と七対子の向聴数・受け入れ、2つの道の最善の集まり、
    七対子寄り（13.2）と七対子側（4.2）の打牌、手本が実際に切った牌を書く

使い方（PC）:
  python research/chiitoitsu/positions.py --games-dir data/riichilab/games4p --since 2026-12-21 \
      --players-json runs/<e8-imit の学習>/players.json --out runs/chiitoitsu/positions.jsonl.gz --workers 8
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.replay import game_id, read_events, red_kinds, walk, yakuhai_of  # noqa: E402
from research.chiitoitsu.routes import classify, lean_kind, turn_bucket, value_tiles  # noqa: E402
from tileeff.tiles import mjai_to_tile  # noqa: E402

EXCLUDE_NAME = re.compile(r"miai|distill|pxr", re.I)   # 手本から必ず外す打ち手（loops.md・NOTICE.md）
LATE_TURN = 13


def defense_reason(k, seat):
    """守りで打牌が決まる場面なら理由、そうでなければ None。"""
    others = [s for s in range(4) if s != seat]
    if any(k.riichi[s] or k.declaring[s] for s in others):
        return "other_riichi"
    if k.discards[seat] + 1 >= LATE_TURN and any(k.melds[s] >= 2 for s in others):
        return "late_two_melds"
    return None


def positions_in_game(events, seats, gid="", min_pairs=2):
    """1半荘から場面の記録を返す。seats: 手本にする席。"""
    out = []
    skipped = {}
    for k, ky, e in walk(events):
        if e.get("type") != "dahai":
            continue
        a = e["actor"]
        if a not in seats or k.hidden[a]:
            continue
        hand = k.hands[a]
        why = None
        if k.melds[a]:
            why = "meld"
        elif k.riichi[a] or k.declaring[a]:
            why = "own_riichi"
        elif sum(hand) != 14 or min(hand) < 0:
            why = "bad_hand"
        elif sum(1 for c in hand if c >= 2) < min_pairs:
            why = "few_pairs"
        else:
            why = defense_reason(k, a)
        if why is None and sum(1 for c in hand if c) < 2:
            why = "one_kind"
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        tile = mjai_to_tile(e["pai"])
        vis = [min(v, 4 - h) for v, h in zip(k.visible, hand)]
        c = classify(list(hand), vis)
        values = value_tiles(k.dora, yakuhai_of(k, a), red_kinds(k, a))
        rows = c.pop("rows")
        rec = {
            "g": gid, "ky": ky, "seat": a, "dahai_n": k.dahai_n[a], "turn": k.discards[a] + 1,
            "tb": turn_bucket(k.discards[a] + 1), "wall": k.wall,
            "round": k.round, "oya": k.oya, "honba": k.start.get("honba", 0),
            "scores": k.start.get("scores"), "place": (k.place or [None] * 4)[a],
            "hand": list(hand), "visible": vis, "dora": sorted(set(k.dora)), "reds": red_kinds(k, a),
            "rivers": [list(r) for r in k.river_seq], "melds_others": [list(m) for m in k.meld_tiles],
            "act": tile, "tsumogiri": bool(e.get("tsumogiri")),
            **c,
            "rows": rows,
            "lean_kind": lean_kind(rows, set(c["lean"]), values),
            "act_lean": tile in c["lean"],
            "act_side": None if c["side"] is None else tile in c["side"],
        }
        out.append(rec)
    return out, skipped


def teacher_bots(players_json):
    """e8-imit の手本に選んだ打ち手の bot_id（名前が Miai 系・pxr の打ち手は必ず外す）。"""
    r = json.loads(Path(players_json).read_text(encoding="utf-8"))
    return {b["bot_id"] for b in r["bots"] if b.get("selected") and not EXCLUDE_NAME.search(str(b.get("name") or ""))}


def teacher_seats(path, games, bots):
    from training.players import game_of, seat_ok
    players, names = game_of(path, games)
    if players is None:
        return []
    seats = []
    for p in players:
        name = (names or [None] * 4)[p["seat"]] if names and len(names) == 4 else ""
        if p["bot_id"] in bots and seat_ok(p) and not EXCLUDE_NAME.search(str(name or "")):
            seats.append(p["seat"])
    return seats


def _work(args):
    path, seats, min_pairs = args
    try:
        events = read_events(path)
        recs, skipped = positions_in_game(events, set(seats), game_id(events, path), min_pairs)
        for r in recs:
            r["file"] = str(path)
            r["date"] = Path(path).parent.name
        return recs, skipped, None
    except Exception as ex:  # 1局の読み込み失敗で全体を止めない
        return [], {}, f"{Path(path).name}: {str(ex)[:160]}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games-dir", type=Path, required=True, help="tools/build_dataset.py の出力（<日付>/*.json.gz）")
    ap.add_argument("--since", default="2026-12-21", help="この日付（フォルダ名）以降だけ。e8-imit の学習に入っていない日")
    ap.add_argument("--until", default="9999-99-99", help="この日付（フォルダ名）まで（その日を含む）")
    ap.add_argument("--players-json", type=Path, required=True, help="e8-imit の学習で書かれた players.json")
    ap.add_argument("--min-pairs", type=int, default=2)
    ap.add_argument("--limit-games", type=int, default=0, help="試しに読む半荘の数（0 = 全部）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    from training.players import load_games
    games = load_games(args.games_dir)
    bots = teacher_bots(args.players_json)
    files = sorted(p for p in args.games_dir.glob("*/*.json.gz") if args.since <= p.parent.name <= args.until)
    if args.limit_games:
        files = files[:args.limit_games]
    jobs = []
    no_info = 0
    for f in files:
        seats = teacher_seats(f, games, bots)
        if seats:
            jobs.append((f, seats, args.min_pairs))
        else:
            no_info += 1
    print(f"手本の打ち手 {len(bots)} 体、半荘 {len(files)}（手本の席がある {len(jobs)}、無い {no_info}）")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n, skipped, errors = 0, {}, []
    with gzip.open(args.out, "wt", encoding="utf-8") as fo, ProcessPoolExecutor(args.workers) as ex:
        for recs, sk, err in ex.map(_work, jobs, chunksize=16):
            for r in recs:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += len(recs)
            for key, v in sk.items():
                skipped[key] = skipped.get(key, 0) + v
            if err:
                errors.append(err)
    print(f"場面 {n} 件を {args.out} に書きました。除いた場面: {skipped}。読めなかった半荘: {len(errors)}")
    for e in errors[:10]:
        print("  ", e)


if __name__ == "__main__":
    main()
