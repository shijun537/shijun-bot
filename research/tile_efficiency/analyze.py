"""RiichiLab の牌譜で、実際の打牌が牌効率どおりだったかを数える（場面ごとの記録を書き出す）。

  python -m research.tile_efficiency.analyze --zip data/riichilab/archives/2026-12-19.zip --games 800 --minutes 25

1. ZIP の中の4人打ちの対局を全部読み、席ごとのボット名と最終順位から「ボットごとの平均順位」を出す
2. そのうち --games 局を無作為に選び、全員の打牌を tileeff で調べる（--minutes を過ぎたら止める）
3. 結果を out/tile_efficiency/decisions.jsonl.gz（1行1場面）と bots.json に書く。集計は report.py

牌譜は RiichiLab (https://riichi.dev) の CC BY 4.0 のもの（2026-12-13 00:00 UTC 以降の対局）だけを使います。
書き出すのは集計に使う数と牌の番号だけで、牌譜そのものは含みません。
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
import threading
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from research.tile_efficiency.replay import decisions, final_ranks  # noqa: E402


def iter_games(zips):
    """(game_id, events) を返す。games.json などのまとめは ("META", bytes)。"""
    from build_dataset import iter_zip_games
    from riichilab_data import CC_BY_SINCE, is_complete, players_of
    for z in zips:
        if Path(z).name[:10] < CC_BY_SINCE:
            raise SystemExit(f"{z}: {CC_BY_SINCE} より前の牌譜は使いません（CC BY 4.0 の対象外）")
        for name, payload in iter_zip_games(z):
            if name == "META":
                yield "META", payload
            elif is_complete(payload) and players_of(payload) == 4:
                yield name, payload


def seat_names(events, meta_by_id, game_id):
    """席ごとのボットの名前。start_game の names か、games.json の情報から。分からなければ None。"""
    names = events[0].get("names")
    if isinstance(names, list) and len(names) == 4 and all(names):
        return [str(n) for n in names]
    m = meta_by_id.get(game_id)
    if m:
        return m
    return None


def parse_meta(blob):
    """games.json から {game_id: [席0..3のボット名/ID]} を作る。形が分からなければ空（中身は記録に出す）。"""
    out = {}
    try:
        data = json.loads(blob)
    except Exception:
        return out
    games = data if isinstance(data, list) else next(
        (v for v in data.values() if isinstance(v, list)), []) if isinstance(data, dict) else []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("game_id") or g.get("id") or g.get("log_id")
        players = g.get("players") or g.get("seats") or g.get("participants")
        if not gid or not isinstance(players, list) or len(players) != 4:
            continue
        names = []
        for p in sorted(players, key=lambda p: p.get("seat", 0) if isinstance(p, dict) else 0):
            if isinstance(p, dict):
                names.append(str(p.get("bot_name") or p.get("name") or p.get("bot_id") or p.get("id")))
            else:
                names.append(str(p))
        out[str(gid)] = names
    return out


def _work(args):
    game_id, events, seed, p2, p3, reasons, no_depth2 = args
    rng = random.Random(seed)

    def depth2(seat, ky, rec):
        s = rec["sh_before"]
        if reasons:  # 理由を調べるとき: 立直のない場面で受け入れ最大を外した打牌は全部、ほかは1向聴の2割
            return (not rec["is_best"] and rec["others_riichi"] == 0) or (s == 1 and rng.random() < 0.2)
        return s == 1 or (s == 2 and rng.random() < p2) or (s >= 3 and rng.random() < p3)

    recs = []
    try:
        for r in decisions(events, depth2=None if no_depth2 else depth2, game_id=game_id):
            recs.append(r)
    except Exception as e:  # 読めない対局は飛ばして数える
        return game_id, [], repr(e)[:200], []
    return game_id, recs, None, kyoku_outcomes(events)


def kyoku_outcomes(events):
    """局ごとに、立直した席（宣言した巡目）と和了（誰が・誰から）を返す。meta.py で使う。"""
    out, cur, turns = [], None, [0] * 4
    for e in events:
        t = e.get("type")
        if t == "start_kyoku":
            cur = {"ky": len(out), "riichi": {}, "hora": []}
            out.append(cur)
            turns = [0] * 4
        elif cur is None:
            continue
        elif t == "dahai":
            turns[e["actor"]] += 1
        elif t == "reach":
            cur["riichi"][str(e["actor"])] = turns[e["actor"]] + 1  # 宣言牌が何打目か
        elif t == "hora":
            cur["hora"].append([e.get("actor"), e.get("target")])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", action="append", required=True, help="download_archives.py で取った ZIP")
    ap.add_argument("--games", type=int, default=800, help="調べる対局数（無作為に選ぶ）")
    ap.add_argument("--minutes", type=float, default=25, help="打牌を調べる時間の上限（分）")
    ap.add_argument("--min-games", type=int, default=100, help="平均順位を出すボットの最少対局数")
    ap.add_argument("--top", type=int, default=10, help="平均順位で上から何体を「上位」とするか")
    ap.add_argument("--p2", type=float, default=0.25, help="2向聴の場面で2手先まで調べる割合")
    ap.add_argument("--p3", type=float, default=0.03, help="3向聴以上の場面で2手先まで調べる割合")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--no-depth2", action="store_true", help="2手先を計算しない（速い。meta.py 用に多くの対局を調べるとき）")
    ap.add_argument("--rank-zip", action="append", default=[],
                    help="ボットの平均順位を、この別の日の ZIP でも数える（運の影響を分けるため）")
    ap.add_argument("--reasons", action="store_true",
                    help="外れの理由を調べる設定（外れは全部2手先まで計算し、上位ボットのいる対局を先に調べる）")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "tile_efficiency")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. 全対局の席の名前と順位
    t0 = time.time()
    meta_by_id, games, meta_sample = {}, {}, None
    no_names = 0
    for gid, ev in iter_games(args.zip):
        if gid == "META":
            meta_sample = meta_sample or ev[:1500].decode("utf-8", "replace")
            meta_by_id.update(parse_meta(ev))
            continue
        ranks = final_ranks(ev)
        if ranks is None:
            continue
        games[gid] = (seat_names(ev, meta_by_id, gid), ranks)
        if len(games) == 1:
            print("最初の start_game:", json.dumps(ev[0], ensure_ascii=False)[:600])
    # games.json が牌譜より後に来た場合に備えて、名前をもう一度引く
    for gid, (names, ranks) in list(games.items()):
        if names is None:
            names = meta_by_id.get(gid)
            games[gid] = (names, ranks)
            no_names += names is None
    print(f"4人打ちの対局: {len(games)}（名前が分からない対局 {no_names}）  読むのにかかった時間 {time.time() - t0:.0f}秒")
    if meta_sample:
        print("games.json の先頭:", meta_sample[:800])

    stat = defaultdict(lambda: [0, 0, 0, 0])  # 名前 → [対局数, 順位の合計, 1位, 4位]
    for names, ranks in games.values():
        if not names:
            continue
        for n, r in zip(names, ranks):
            s = stat[n]
            s[0] += 1
            s[1] += r
            s[2] += r == 1
            s[3] += r == 4
    bots = sorted(({"name": n, "games": s[0], "avg_rank": s[1] / s[0], "first": s[2] / s[0], "fourth": s[3] / s[0]}
                   for n, s in stat.items()), key=lambda b: b["avg_rank"])
    eligible = [b for b in bots if b["games"] >= args.min_games]
    top = {b["name"] for b in eligible[:args.top]}
    for i, b in enumerate(eligible):
        b["tier"] = "top" if b["name"] in top else "other"
    print(f"ボット {len(bots)} 体、うち {args.min_games} 局以上 {len(eligible)} 体。上位 {len(top)} 体:")
    for b in eligible[:args.top + 5]:
        print(f"  {b['name'][:40]:40s} {b['games']:5d}局 平均順位 {b['avg_rank']:.3f}  {'上位' if b['name'] in top else ''}")
    (args.out / "bots.json").write_text(json.dumps({"bots": bots, "top": sorted(top), "min_games": args.min_games},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    tier_of = {b["name"]: b.get("tier", "few") for b in bots}
    if args.rank_zip:  # 別の日の平均順位（調べる対局とは別の対局なので、その対局の運が入らない）
        other = defaultdict(lambda: [0, 0])
        for gid, ev in iter_games(args.rank_zip):
            if gid == "META":
                continue
            ranks = final_ranks(ev)
            names = ev[0].get("names")
            if ranks and isinstance(names, list) and len(names) == 4:
                for n, r in zip(names, ranks):
                    other[str(n)][0] += 1
                    other[str(n)][1] += r
        for b in bots:
            o = other.get(b["name"])
            b["other_day_games"] = o[0] if o else 0
            b["other_day_avg_rank"] = o[1] / o[0] if o else None
        print(f"別の日の平均順位: {sum(1 for b in bots if b.get('other_day_games', 0) >= args.min_games)} 体が"
              f"{args.min_games}局以上")
        (args.out / "bots.json").write_text(json.dumps({"bots": bots, "top": sorted(top), "min_games": args.min_games},
                                                       ensure_ascii=False, indent=1), encoding="utf-8")

    # 2. 無作為に選んだ対局の打牌を調べる
    rng = random.Random(args.seed)
    pick = sorted(games)
    rng.shuffle(pick)
    if args.reasons:  # 上位ボットが1体でもいる対局を先に
        pick.sort(key=lambda g: not any(n in top for n in (games[g][0] or [])))
    order = {g: i for i, g in enumerate(pick[:args.games])}
    pick = set(order)

    # Pool は渡した対局を先にどんどん読み込むので、同時に抱える対局の数を絞る（メモリを使いすぎないように）
    slots = threading.Semaphore(args.workers * 4)
    stop = threading.Event()

    def jobs():  # ZIP の中の順ではなく、選んだ順に調べる（時間切れでも上位の対局が先に入るように）
        chosen = {}
        for gid, ev in iter_games(args.zip):
            if gid in pick:
                if not args.reasons:  # 無作為に選んだときは ZIP の順のままでよい（全部をメモリに持たない）
                    slots.acquire()
                    if stop.is_set():
                        return
                    yield gid, ev, rng.randrange(1 << 30), args.p2, args.p3, args.reasons, args.no_depth2
                    continue
                chosen[gid] = ev
        for gid in sorted(chosen, key=order.get):
            slots.acquire()
            if stop.is_set():
                return
            yield gid, chosen.pop(gid), rng.randrange(1 << 30), args.p2, args.p3, args.reasons, args.no_depth2

    t1 = time.time()
    n_games = n_dec = 0
    errors = []
    stopped = False
    with gzip.open(args.out / "decisions.jsonl.gz", "wt", encoding="utf-8") as f, \
            gzip.open(args.out / "kyoku.jsonl.gz", "wt", encoding="utf-8") as fk, Pool(args.workers) as pool:
        for gid, recs, err, kyokus in pool.imap_unordered(_work, jobs(), chunksize=1):
            slots.release()
            if isinstance(err, str):
                errors.append((gid, err))
                continue
            names, ranks = games[gid]
            fk.write(json.dumps({"g": gid, "names": names, "ranks": ranks, "kyoku": kyokus}, ensure_ascii=False,
                                separators=(",", ":")) + "\n")
            for r in recs:
                s = r["seat"]
                r["name"] = names[s] if names else None
                r["tier"] = tier_of.get(names[s], "few") if names else "unknown"
                r["rank"] = ranks[s]
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
            n_games += 1
            n_dec += len(recs)
            if n_games % 50 == 0:
                print(f"  {n_games} 局 {n_dec} 場面  {time.time() - t1:.0f}秒", flush=True)
            if time.time() - t1 > args.minutes * 60:
                stopped = True
                stop.set()
                for _ in range(args.workers * 8):
                    slots.release()
                pool.terminate()
                break
    summary = {"games_total": len(games), "games_analyzed": n_games, "decisions": n_dec, "errors": errors[:20],
               "n_errors": len(errors), "stopped_by_time": stopped, "seconds": round(time.time() - t1),
               "workers": args.workers, "zips": [Path(z).name for z in args.zip],
               "params": {k: v for k, v in vars(args).items() if k not in ("zip", "out")}}
    (args.out / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
