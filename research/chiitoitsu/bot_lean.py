"""次の計画の段0: 手本の打ち手ごとに、七対子寄りの割合を数え、外す打ち手を決める（標準ライブラリと numpy だけ）。

数えるのは positions.py の場面のうち、「七対子の向聴数 < 通常の手」で七対子寄りの打牌がある plain の局面
（前の測りの判定と同じ定義）。手本が実際に七対子寄りの打牌をした割合を打ち手ごとに出す。
外す線（holojan/chiitoitsu-next-plan-20261224.md、走らせる前に決めたもの）:
  打ち手の割合の95%区間（半荘ごとのブートストラップ）の下限が、同じ場面での手本全体の割合より上 → 外す
外したあとの手本そのものの割合（同じ定義）と、残る手本の席の割合も出す。

  python research/chiitoitsu/bot_lean.py --positions runs/chiitoitsu/positions-train.jsonl.gz \
      --games-dir data/riichilab/games4p --players-json runs/hj-imit-n1221/players.json --out runs/chiitoitsu/bot_lean.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPS = 2000


def is_target(r):
    return r["pairs"] >= 4 and r["cmp"] == "<" and r["lean"] and r["lean_kind"] == "plain"


def boot_rate(per_game, reps=REPS, seed=0):
    """per_game: [(当たり, 数), ...]。半荘を引き直した割合の95%区間。"""
    a = np.array(per_game, dtype=float)
    if len(a) == 0 or a[:, 1].sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (reps, len(a)))
    num, den = a[idx, 0].sum(1), a[idx, 1].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = num / den
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def decide(recs, bot_of, seat_counts):
    """recs: 場面、bot_of(file, seat) -> bot_id、seat_counts: {bot_id: 手本の席の数}。"""
    per_bot = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in recs:
        if not is_target(r):
            continue
        b = bot_of(r["file"], r["seat"])
        if b is None:
            continue
        c = per_bot[b][r["g"]]
        c[0] += r["act"] in r["lean"]
        c[1] += 1
    tot_hit = sum(c[0] for g in per_bot.values() for c in g.values())
    tot_n = sum(c[1] for g in per_bot.values() for c in g.values())
    overall = tot_hit / tot_n if tot_n else float("nan")
    rows, out = [], set()
    for b, games in per_bot.items():
        pg = list(games.values())
        hit, n = sum(x[0] for x in pg), sum(x[1] for x in pg)
        ci = boot_rate(pg, seed=int(b) if str(b).isdigit() else 0)
        drop = bool(ci and ci[0] > overall)
        if drop:
            out.add(b)
        rows.append({"bot_id": b, "rate": hit / n, "n": n, "games": len(pg), "ci": ci, "exclude": drop,
                     "teacher_seats": seat_counts.get(b, 0)})
    rows.sort(key=lambda x: -x["rate"])
    kept_hit = sum(c[0] for b, g in per_bot.items() if b not in out for c in g.values())
    kept_n = sum(c[1] for b, g in per_bot.items() if b not in out for c in g.values())
    seats_all = sum(seat_counts.values())
    seats_kept = sum(v for b, v in seat_counts.items() if b not in out)
    after = kept_hit / kept_n if kept_n else float("nan")
    return {"overall_rate": overall, "target_positions": tot_n, "excluded": sorted(out, key=str),
            "rate_after": after, "relative_drop": (overall - after) / overall if overall else None,
            "seats_kept_share": seats_kept / seats_all if seats_all else None,
            "note": "50体ほどを並べて比べるので、偶然で外れる打ち手も出うる（5%の区間の外に1〜2体）",
            "bots": rows}


def main(argv=None):
    from training.players import game_of, load_games, seat_ok
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=Path, required=True)
    ap.add_argument("--games-dir", type=Path, required=True)
    ap.add_argument("--players-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    from research.chiitoitsu.positions import teacher_bots
    bots = teacher_bots(args.players_json)
    games = load_games(args.games_dir)
    with gzip.open(args.positions, "rt", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    cache = {}

    def bot_of(path, seat):
        if path not in cache:
            players, _ = game_of(path, games)
            cache[path] = {p["seat"]: p["bot_id"] for p in (players or [])}
        return cache[path].get(seat)
    seat_counts = defaultdict(int)
    for path in {r["file"] for r in recs}:
        players, _ = game_of(path, games)
        for p in players or []:
            if p["bot_id"] in bots and seat_ok(p):
                seat_counts[p["bot_id"]] += 1
    res = decide(recs, bot_of, dict(seat_counts))
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"対象の局面 {res['target_positions']}、手本全体の七対子寄り {res['overall_rate']:.2%}")
    print(f"外す打ち手 {len(res['excluded'])} 体: {res['excluded']}")
    print(f"外したあとの手本の七対子寄り {res['rate_after']:.2%}（相対の下がり {res['relative_drop']:.1%}）、"
          f"残る手本の席 {res['seats_kept_share']:.1%}")


if __name__ == "__main__":
    main()
