"""一時的な集計（計画づくり用、マージしない）。牌譜の ZIP の games.json から、打ち手（ボット）単位で絞ったときに
何局・何場面残るか、残った打ち手が別の日にも強いかを数える。

  python tmp_count/count_players.py data/riichilab/archives/*.zip --rank-days 4 --sample-games 100
  # Miai 系・pxr などを手本から外したときも数える（2026-12-21 追加。付けなければ出力は前と同じ）
  python tmp_count/count_players.py data/riichilab/archives/*.zip --exclude-ids 553,833,885,900,906,842 --exclude-name "miai|distill|pxr"
"""
import argparse
import gzip
import json
import math
import random
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def load_zip(path):
    date = Path(path).name[:10]
    games, names, logs = [], {}, []
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            base = info.filename.rsplit("/", 1)[-1]
            if base == "games.json":
                data = json.loads(z.read(info))
                for g in data.get("games", []):
                    if g.get("player_count") == 4 and len(g.get("players") or []) == 4:
                        games.append(g)
            elif base.endswith((".jsonl.gz", ".json.gz", ".jsonl")) and len(logs) < 400:
                logs.append(info.filename)
        # ボット名は start_game の names から（表示用）。先頭の数百局だけ見る
        uuid2names = {}
        for fn in logs:
            raw = z.read(fn)
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            first = json.loads(raw.split(b"\n", 1)[0])
            if first.get("type") == "start_game" and first.get("game_uuid"):
                uuid2names[first["game_uuid"]] = first.get("names")
    for g in games:
        nm = uuid2names.get(g.get("game_uuid"))
        if nm and len(nm) == 4:
            for p in g["players"]:
                names.setdefault(p["bot_id"], nm[p["seat"]])
    return date, games, names, logs


def stats(rows):
    n = len(rows)
    if not n:
        return None
    m = sum(rows) / n
    var = sum((r - m) ** 2 for r in rows) / max(n - 1, 1)
    se = math.sqrt(var / n)
    return {"n": n, "mean": m, "se": se, "ucb": m + 1.96 * se}


def spearman(x, y):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(o):
            r[i] = k
        return r
    rx, ry = rk(x), rk(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zips", nargs="+")
    ap.add_argument("--rank-days", type=int, default=4, help="前の何日で打ち手を選び、残りの日で確かめるか")
    ap.add_argument("--min-games", type=int, default=200)
    ap.add_argument("--sample-games", type=int, default=100)
    ap.add_argument("--exclude-ids", default="", help="手本から外す打ち手の bot_id（カンマ区切り）")
    ap.add_argument("--exclude-name", default="", help="名前がこの正規表現に合う打ち手も外す（大文字小文字は区別しない）")
    args = ap.parse_args()

    all_games, names, sample_logs = [], {}, []
    for zp in sorted(args.zips):
        date, games, nm, logs = load_zip(zp)
        print(f"{date}: 4人打ち {len(games)} 局（games.json）")
        for g in games:
            g["_date"] = date
        all_games += games
        names.update(nm)
        sample_logs += [(zp, l) for l in logs[:args.sample_games // len(args.zips) + 1]]
    dates = sorted({g["_date"] for g in all_games})
    rank_dates, test_dates = set(dates[:args.rank_days]), set(dates[args.rank_days:])
    print(f"日: {dates}（選ぶ日 {sorted(rank_dates)}、確かめる日 {sorted(test_dates)}）")

    bad = sum(1 for g in all_games for p in g["players"] if p.get("is_disconnected") or p.get("is_penalized"))
    G = len(all_games)
    print(f"全 {G} 局・{4 * G} 席。切断か罰則のついた席 {bad}（{bad / (4 * G):.2%}）")

    def seat_ok(p):
        return not (p.get("is_disconnected") or p.get("is_penalized"))

    def per_bot(gs):
        d = defaultdict(list)
        for g in gs:
            for p in g["players"]:
                if seat_ok(p):
                    d[p["bot_id"]].append(p["rank"])
        return {b: stats(v) for b, v in d.items()}

    full = per_bot(all_games)
    rk = per_bot([g for g in all_games if g["_date"] in rank_dates])
    te = per_bot([g for g in all_games if g["_date"] in test_dates])
    print(f"打ち手 {len(full)} 体。局数の分布: " + "、".join(
        f"{k}局以上 {sum(1 for s in full.values() if s['n'] >= k)} 体" for k in (50, 100, 200, 500, 1000, 2000)))

    # --- 反証1回: 前の日で強い打ち手は、後の日も強いか ---
    both = [b for b in rk if rk[b]["n"] >= args.min_games and te.get(b) and te[b]["n"] >= args.min_games]
    rho = spearman([rk[b]["mean"] for b in both], [te[b]["mean"] for b in both])
    print(f"\n[確かめ] 両方の期間で {args.min_games} 局以上の打ち手 {len(both)} 体: 前の期間と後の期間の平均順位の順位相関 ρ = {rho:+.2f}")
    for N in (10, 20, 30):
        topR = sorted(both, key=lambda b: rk[b]["mean"])[:N]
        topT = set(sorted(both, key=lambda b: te[b]["mean"])[:N])
        wmean = sum(te[b]["mean"] * te[b]["n"] for b in topR) / sum(te[b]["n"] for b in topR)
        print(f"  前の期間の上位{N}体: 後の期間でも上位{N}に残ったのは {len(topR & topT) if isinstance(topR, set) else len(set(topR) & topT)} 体、後の期間の平均順位 {wmean:.3f}"
              f"（前の期間 {sum(rk[b]['mean'] * rk[b]['n'] for b in topR) / sum(rk[b]['n'] for b in topR):.3f}）")
    topU = sorted([b for b in both], key=lambda b: rk[b]["ucb"])[:20]
    print(f"  前の期間の『上限（平均+1.96×標準誤差）』の小さい20体: 後の期間の平均順位 "
          f"{sum(te[b]['mean'] * te[b]['n'] for b in topU) / sum(te[b]['n'] for b in topU):.3f}")

    # --- 場面数: 1席1局あたり何場面か（再生して数える） ---
    per_seat = None
    try:
        import tempfile
        from build_dataset import iter_decisions
        tot = ng = 0
        random.Random(0).shuffle(sample_logs)
        for zp, fn in sample_logs[:args.sample_games]:
            with zipfile.ZipFile(zp) as z:
                raw = z.read(fn)
            with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as f:
                f.write(raw if raw[:2] == b"\x1f\x8b" else gzip.compress(raw))
                tmp = f.name
            try:
                tot += sum(1 for _ in iter_decisions(tmp))
                ng += 1
            except Exception as e:
                print("  再生できなかった:", fn, str(e)[:100])
        per_seat = tot / ng / 4 if ng else None
        if per_seat:
            print(f"\n場面数: {ng} 局を再生、1局 {tot / ng:.0f} 場面（1席あたり {per_seat:.0f}）")
    except Exception as e:
        print("場面数を数えられませんでした:", e)
    ps = per_seat or 200

    # --- 案ごとの量と質（7日全部で選んだとき。質は「選ぶ日」で選び「確かめる日」の平均順位で見る） ---
    def report(label, pick_full, pick_rank, weight=None):
        # 量: 全日で選んだときの席数
        seats = wsum = w2 = 0.0
        for g in all_games:
            for p in g["players"]:
                if not seat_ok(p):
                    continue
                w = weight(p, g, full) if weight else (1.0 if pick_full(p, g, full) else 0.0)
                if w > 0:
                    seats += 1
                    wsum += w
                    w2 += w * w
        # 質: 選ぶ日で選び、確かめる日に手本になる席の、その打ち手の確かめる日の平均順位
        num = den = 0.0
        for g in all_games:
            if g["_date"] not in test_dates:
                continue
            for p in g["players"]:
                if not seat_ok(p):
                    continue
                s = te.get(p["bot_id"])
                w = weight(p, g, rk) if weight else (1.0 if pick_rank(p, g, rk) else 0.0)
                if w > 0 and s:
                    num += w * s["mean"]
                    den += w
        q = num / den if den else float("nan")
        bots = len({p["bot_id"] for g in all_games for p in g["players"]
                    if seat_ok(p) and (weight(p, g, full) if weight else pick_full(p, g, full))})
        extra = f"・重みの合計 {wsum:,.0f} 席ぶん・実効 {wsum ** 2 / w2:,.0f} 席" if weight else ""
        print(f"| {label} | {bots} | {seats:,.0f} | {seats / (4 * G):.0%} | {seats * ps / 1e6:.1f}M{extra} | {q:.3f} |")

    def topn(N):
        def f(p, g, table):
            elig = sorted((b for b, s in table.items() if s["n"] >= args.min_games), key=lambda b: table[b]["mean"])
            return p["bot_id"] in set(elig[:N])
        cache = {}
        def g2(p, g, table):
            k = id(table)
            if k not in cache:
                elig = sorted((b for b, s in table.items() if s["n"] >= args.min_games), key=lambda b: table[b]["mean"])
                cache[k] = set(elig[:N])
            return p["bot_id"] in cache[k]
        return g2

    def ucb_below(th):
        def f(p, g, table):
            s = table.get(p["bot_id"])
            return bool(s and s["n"] >= args.min_games and s["ucb"] <= th)
        return f

    def top2(p, g, table):
        return p["rank"] <= 2

    def every(p, g, table):
        return True

    def tier_weight(p, g, table):
        cache_key = id(table)
        if cache_key not in tier_weight.cache:
            elig = sorted((b for b, s in table.items() if s["n"] >= args.min_games), key=lambda b: table[b]["ucb"])
            k = len(elig)
            w = {}
            for i, b in enumerate(elig):
                q = i / k
                w[b] = 1.0 if q < 0.2 else 0.6 if q < 0.4 else 0.3 if q < 0.6 else 0.1 if q < 0.8 else 0.0
            tier_weight.cache[cache_key] = w
        return tier_weight.cache[cache_key].get(p["bot_id"], 0.0)
    tier_weight.cache = {}

    print(f"\n| 案 | 打ち手の数 | 手本にする席（7日） | 全席のうち | 場面（1席 {ps:.0f} 場面で換算） | 手本の打ち手の、確かめる日の平均順位 |")
    print("|---|---:|---:|---:|---:|---:|")
    report("全部（all）", every, every)
    report("各局の上位2人（今の初期値 top2）", top2, top2)
    for N in (10, 20, 30, 50):
        report(f"平均順位の上位{N}体（{args.min_games}局以上）", topn(N), topn(N))
    for th in (2.40, 2.45, 2.50):
        report(f"上限（平均+1.96×標準誤差）が {th:.2f} 以下（{args.min_games}局以上）", ucb_below(th), ucb_below(th))
    report("重みづけ（上限の順で5段: 1.0/0.6/0.3/0.1/0）", None, None, weight=tier_weight)

    excluded = {int(x) for x in args.exclude_ids.split(",") if x.strip()}
    if args.exclude_name:
        rx = re.compile(args.exclude_name, re.I)
        excluded |= {b for b, n in names.items() if rx.search(str(n))}
    if excluded:
        def ucb_below_ex(th):
            base = ucb_below(th)
            return lambda p, g, table: p["bot_id"] not in excluded and base(p, g, table)
        report(f"上限が 2.50 以下（{args.min_games}局以上）、外す打ち手 {len(excluded)} 体を除く", ucb_below_ex(2.50), ucb_below_ex(2.50))
        sel = sorted((b for b, s in full.items() if s["n"] >= args.min_games and s["ucb"] <= 2.50), key=lambda b: full[b]["ucb"])
        print(f"\n上限 2.50 以下の全 {len(sel)} 体（7日、上限の小さい順。× は外す打ち手、? は名前が分からない打ち手）:")
        for b in sel:
            s = full[b]
            mark = "×" if b in excluded else ("?" if b not in names else " ")
            print(f" {mark} {str(names.get(b, b))[:28]:28s} id {b:>5}  {s['n']:5d}局  平均順位 {s['mean']:.3f}  上限 {s['ucb']:.3f}")

    print("\n上位30体（7日、上限の小さい順）:")
    elig = sorted((b for b, s in full.items() if s["n"] >= args.min_games), key=lambda b: full[b]["ucb"])
    for b in elig[:30]:
        s = full[b]
        print(f"  {str(names.get(b, b))[:28]:28s} id {b:>5}  {s['n']:5d}局  平均順位 {s['mean']:.3f}  上限 {s['ucb']:.3f}")


if __name__ == "__main__":
    main()
