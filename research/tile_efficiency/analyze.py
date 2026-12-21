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
import zlib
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


def _zip_members(zip_path):
    """ZIP の中の牌譜ファイルの名前を返す（build_dataset.py と同じ見分け方）。"""
    import zipfile
    from build_dataset import LOG_SUFFIXES, META_NAMES
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            base = info.filename.rsplit("/", 1)[-1]
            if info.is_dir():
                continue
            if base in META_NAMES:
                yield "META", info.filename
            elif base.endswith(LOG_SUFFIXES):
                yield "LOG", info.filename


def _read_member(z, member):
    """ZIP の1ファイルから (game_id, 番号, events) を返す。1ファイルに何局あっても扱う。"""
    from build_dataset import split_games
    from riichilab_data import read_events
    base = member.rsplit("/", 1)[-1]
    stem = base.split(".", 1)[0]
    games = split_games(read_events(z.read(member)))
    for i, g in enumerate(games):
        yield (stem if len(games) == 1 else f"{stem}-{i}"), i, g


def _scan_zip(zip_path):
    """1つの ZIP の4人打ちの対局について、(game_id, ファイル名, 番号, 席の名前, 最終順位) と games.json の中身を返す。

    別々の CPU のコアで ZIP ごとに動かせるように、プロセスの外の状態を使いません。
    """
    import zipfile
    from riichilab_data import CC_BY_SINCE, is_complete, players_of
    if Path(zip_path).name[:10] < CC_BY_SINCE:
        raise SystemExit(f"{zip_path}: {CC_BY_SINCE} より前の牌譜は使いません（CC BY 4.0 の対象外）")
    out, metas, first = [], [], None
    with zipfile.ZipFile(zip_path) as z:
        for kind, member in _zip_members(zip_path):
            if kind == "META":
                metas.append(z.read(member))
                continue
            for gid, idx, ev in _read_member(z, member):
                if not (is_complete(ev) and players_of(ev) == 4):
                    continue
                ranks = final_ranks(ev)
                if ranks is None:
                    continue
                names = ev[0].get("names")
                names = [str(n) for n in names] if isinstance(names, list) and len(names) == 4 and all(names) else None
                first = first or json.dumps(ev[0], ensure_ascii=False)[:600]
                out.append((gid, str(zip_path), member, idx, names, ranks))
    return out, metas, first


_OPEN_ZIPS: dict = {}  # コアごとに、開いた ZIP を使い回す（目次を毎回読まないように）


def _load_game(zip_path, member, idx):
    import zipfile
    z = _OPEN_ZIPS.get(zip_path)
    if z is None:
        z = _OPEN_ZIPS[zip_path] = zipfile.ZipFile(zip_path)
    for _gid, i, ev in _read_member(z, member):
        if i == idx:
            return ev
    raise KeyError(f"{zip_path}:{member}#{idx}")


def scan_all(zips, workers):
    """ZIP ごとに別のコアで読み、全部の対局の一覧をまとめる。"""
    with Pool(max(1, min(workers, len(zips)))) as pool:
        return pool.map(_scan_zip, [str(z) for z in zips])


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
    game_id, events, seed, p2, p3, policy, d2_sample, light, win_cfg = args
    if isinstance(events, tuple):  # (ZIP, ファイル名, 番号) なら、このコアで読む
        try:
            events = _load_game(*events)
        except Exception as e:
            return game_id, [], repr(e)[:200], []
    rng = random.Random(seed)

    def depth2(seat, ky, rec):
        s = rec["sh_before"]
        deviation = not rec["is_best"] and rec["others_riichi"] == 0
        # sample: 外れかどうかに関係なく無作為に選んだ場面。「2手先も最大」の割合は、この場面だけで数える
        # （外れだけに2手先を計算すると、その割合は必ず 0% になってしまうため）
        if policy == "reasons":  # 理由を調べるとき: 立直のない場面の外れは全部、ほかに1向聴の2割
            sample = s == 1 and rng.random() < 0.2
        elif policy == "deviations":  # 外れは全部、ほかに向聴数によらず d2_sample の割合
            sample = rng.random() < d2_sample
        else:
            sample = s == 1 or (s == 2 and rng.random() < p2) or (s >= 3 and rng.random() < p3)
        rec["d2_sample"] = sample
        return sample or (policy in ("reasons", "deviations") and deviation)

    win = None
    if win_cfg is not None:  # k枚以内の和了確率（別の物差し）。2手先の抽選とは別の乱数を使い、今の結果を変えない
        extra, max_sh, share = win_cfg
        rng_w = random.Random(seed ^ 0x5EED)

        def win(seat, ky, rec):
            # 他家の立直がある場面は数えない（和了確率は自分のツモだけの計算なので、比べる意味が薄く、重い）
            if rec["sh_before"] > max_sh or rec["others_riichi"] > 0 or rng_w.random() >= share:
                return None
            return extra

    recs = []
    try:
        for r in decisions(events, depth2=None if policy == "none" else depth2, game_id=game_id, light=light,
                           win=win):
            recs.append(r)
    except Exception as e:  # 読めない対局は飛ばして数える
        return game_id, [], repr(e)[:200], []
    if recs:  # その対局の最後の局（オーラス）の印。牌譜の局の数から決める（軽い実行でも同じになるように）
        last = sum(1 for e in events if e.get("type") == "start_kyoku") - 1
        for r in recs:
            r["last_kyoku"] = r["ky"] == last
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
    ap.add_argument("--minutes", type=float, default=25,
                    help="打牌を調べる時間の上限（分）。0 なら時間で止めず、--games 局を全部調べる（毎回同じ対局になる）")
    ap.add_argument("--min-games", type=int, default=100, help="平均順位を出すボットの最少対局数")
    ap.add_argument("--top", type=int, default=10, help="平均順位で上から何体を「上位」とするか")
    ap.add_argument("--p2", type=float, default=0.25, help="2向聴の場面で2手先まで調べる割合")
    ap.add_argument("--p3", type=float, default=0.03, help="3向聴以上の場面で2手先まで調べる割合")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--no-depth2", action="store_true", help="2手先を計算しない（速い。meta.py 用に多くの対局を調べるとき）")
    ap.add_argument("--rank-zip", action="append", default=[],
                    help="ボットの平均順位を、この別の日の ZIP でも数える（運の影響を分けるため）")
    ap.add_argument("--d2-sample", type=float, default=0.02,
                    help="--deviation-depth2 のとき、外れ以外も含めて2手先を計算する場面の割合（「2手先も最大」の列に使う）")
    ap.add_argument("--deviation-depth2", action="store_true",
                    help="2手先は、立直のない場面で受け入れ最大を外した打牌だけ計算する（外れの理由を多くの対局で調べるとき）")
    ap.add_argument("--rank-from-rest", action="store_true",
                    help="ボットの平均順位を、調べなかった対局だけからも数える（調べた対局の運が入らない。--rank-zip の代わり）")
    ap.add_argument("--reasons", action="store_true",
                    help="外れの理由を調べる設定（外れは全部2手先まで計算し、上位ボットのいる対局を先に調べる）")
    ap.add_argument("--light", action="store_true",
                    help="軽い実行: 2手先を計算せず、他家の立直がある場面と孤立した字牌がある場面だけを数える（押し引きと役牌を多くの対局で）")
    ap.add_argument("--win-extra", type=int, default=None,
                    help="k枚以内の和了確率（Li & Yan 2019）も計算する。k = 向聴数 + 1 + この値（1 なら寄り道1枚まで）")
    ap.add_argument("--win-max-shanten", type=int, default=1,
                    help="和了確率を計算する場面の向聴数の上限（2向聴以上は重い）")
    ap.add_argument("--win-share", type=float, default=1.0, help="和了確率を計算する場面の割合")
    ap.add_argument("--shard", default=None,
                    help="i/n: 選んだ対局のうち、選んだ順で i 番目から n 個おきだけを調べる（0 ≤ i < n）。"
                         "どの対局を選ぶか・ボットの順位は分けないときと同じ。分けた結果は merge_shards.py でまとめる")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "tile_efficiency")
    args = ap.parse_args(argv)
    policy = ("none" if args.no_depth2 or args.light else "reasons" if args.reasons
              else "deviations" if args.deviation_depth2 else "default")
    win_cfg = None if args.win_extra is None else (args.win_extra, args.win_max_shanten, args.win_share)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. 全対局の席の名前と順位（ZIP ごとに別のコアで読む）
    t0 = time.time()
    meta_by_id, games, where, meta_sample, first = {}, {}, {}, None, None
    scanned = scan_all(args.zip, args.workers)
    for _out, metas, fst in scanned:
        first = first or fst
        for m in metas:
            meta_sample = meta_sample or m[:1500].decode("utf-8", "replace")
            meta_by_id.update(parse_meta(m))
    no_names = 0
    for out, _metas, _fst in scanned:
        for gid, zp, member, idx, names, ranks in out:
            names = names or meta_by_id.get(gid)
            no_names += names is None
            games[gid] = (names, ranks)
            where[gid] = (zp, member, idx)
    del scanned
    if first:
        print("最初の start_game:", first)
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
        for out, _metas, _fst in scan_all(args.rank_zip, args.workers):
            for _gid, _zp, _member, _idx, names, ranks in out:
                if names:
                    for n, r in zip(names, ranks):
                        other[n][0] += 1
                        other[n][1] += r
        for b in bots:
            o = other.get(b["name"])
            b["other_day_games"] = o[0] if o else 0
            b["other_day_avg_rank"] = o[1] / o[0] if o else None
        print(f"別の日の平均順位: {sum(1 for b in bots if b.get('other_day_games', 0) >= args.min_games)} 体が"
              f"{args.min_games}局以上")
        (args.out / "bots.json").write_text(json.dumps({"bots": bots, "top": sorted(top), "min_games": args.min_games},
                                                       ensure_ascii=False, indent=1), encoding="utf-8")

    # 2. 無作為に選んだ対局の打牌を調べる（どの対局を選ぶかは --seed と ZIP の中身だけで決まる）
    rng = random.Random(args.seed)
    pick = sorted(games)
    rng.shuffle(pick)
    if args.reasons:  # 上位ボットが1体でもいる対局を先に
        pick.sort(key=lambda g: not any(n in top for n in (games[g][0] or [])))
    order = {g: i for i, g in enumerate(pick[:args.games])}
    pick = set(order)
    if args.rank_from_rest:  # 調べない対局だけで数えた平均順位（meta.py の「運が入らない」順位に使う）
        rest = defaultdict(lambda: [0, 0])
        for gid, (names, ranks) in games.items():
            if gid in pick or not names:
                continue
            for n, r in zip(names, ranks):
                rest[n][0] += 1
                rest[n][1] += r
        for b in bots:
            o = rest.get(b["name"])
            b["other_day_games"] = o[0] if o else 0
            b["other_day_avg_rank"] = o[1] / o[0] if o else None
        print(f"調べない対局での平均順位: {sum(1 for b in bots if b['other_day_games'] >= args.min_games)} 体が"
              f"{args.min_games}局以上")
        (args.out / "bots.json").write_text(json.dumps({"bots": bots, "top": sorted(top), "min_games": args.min_games,
                                                        "other_rank": "rest"}, ensure_ascii=False, indent=1),
                                            encoding="utf-8")

    if args.shard:  # 選ぶ対局と順位は全体で決めてから、調べる対局だけを分ける
        si, sn = (int(x) for x in args.shard.split("/"))
        if not 0 <= si < sn:
            raise SystemExit(f"--shard は i/n（0 ≤ i < n）です: {args.shard}")
        order = {g: i for g, i in order.items() if i % sn == si}
        print(f"分けて調べる: {si}/{sn} で {len(order)} 局")

    # Pool は渡した対局を先にどんどん読み込むので、同時に抱える対局の数を絞る（メモリを使いすぎないように）
    slots = threading.Semaphore(args.workers * 4)
    stop = threading.Event()

    def jobs():  # 選んだ順に調べる（--reasons なら上位の対局が先。時間切れでもそれが入るように）
        for gid in sorted(order, key=order.get):
            slots.acquire()
            if stop.is_set():
                return
            yield (gid, where[gid], zlib.crc32(f"{args.seed}:{gid}".encode()), args.p2, args.p3, policy, args.d2_sample,
                   args.light, win_cfg)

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
            if args.minutes > 0 and time.time() - t1 > args.minutes * 60:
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
