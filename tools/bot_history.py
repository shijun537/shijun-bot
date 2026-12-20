"""ボットのランク戦の成績を RiichiLab の公開データから集める（トークン不要）。

  python tools/bot_history.py --bot-id 1234
  python tools/bot_history.py --bot-id 1234 --logs 50      直近50局の牌譜も取り、打ち方を集計する
  python tools/bot_history.py --bot-id 1234 --since 2026-12-20   この日以降の対局だけを集計する
  python tools/bot_history.py --bot-id 1234 --versions docs/model_versions.csv   モデルの版ごとに分けて集計する

ボットID は RiichiLab の My Bots からボットのページを開いたときの URL の数字です。

出力（初期値は data/history/<ボットID>/。data/ は Git に入りません）:
  history.json   対局ごとの記録（順位・持ち点・レーティングの増減・切断・ペナルティ）
  history.csv    同じものを表計算ソフトで開ける形にしたもの
  games/         --logs で取った牌譜（1局1ファイル、gzip の JSONL）

画面には、順位の分布・平均順位・切断やペナルティの回数、--logs を付けたときは
和了率・放銃率・立直率・副露率などを出します。
"""

import argparse
import csv
import io
import json
import sys
import urllib.parse
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from riichilab_data import (  # noqa: E402
    API, add_play_stats, fetch, fetch_json, game_log_url, is_complete, new_stats,
    read_events, stats_lines, write_atomic,
)

PAGE = 20  # 1回に取る件数（API の上限に合わせる）
FIELDS = ["game_id", "game_type", "player_count", "played_at", "seat", "rank", "score",
          "rating_before", "rating_delta", "is_disconnected", "is_penalized"]


def get_history(bot_id, max_games, get=fetch_json):
    """新しい順に最大 max_games 件の対局を取る。ページの食い違いは見逃さずに止める。"""
    rows, seen, cursor, offset, total = [], set(), None, 0, None
    while len(rows) < max_games:
        q = {"limit": PAGE, "offset": offset}
        if cursor:
            q["cursor"] = cursor
        res = get(f"{API}/bots/{bot_id}/games?{urllib.parse.urlencode(q)}")
        if not res.get("ok"):
            raise RuntimeError(f"API がエラーを返しました: {res}")
        data = res["data"]
        if total is None:
            total = data["total"]
        elif data["total"] != total:
            raise RuntimeError("取っている間に対局が増えました。少し待ってからやり直してください。")
        for g in data["games"]:
            if g["game_id"] in seen:
                raise RuntimeError(f"同じ対局が2回出てきました: {g['game_id']}")
            seen.add(g["game_id"])
            rows.append(g)
        if not data["has_more"] or not data["games"]:
            break
        if not data.get("next_cursor") or data["next_cursor"] == cursor:
            raise RuntimeError("次のページへ進めませんでした（API の形が変わった可能性があります）。")
        cursor, offset = data["next_cursor"], offset + PAGE
    return rows[:max_games], total


def summary_lines(rows):
    games = [g for g in rows if g.get("game_type") == "ranked"]
    if not games:
        return ["ランク戦の記録がありません。"]
    n = len(games)
    players = max(g["player_count"] for g in games)
    ranks = Counter(g["rank"] for g in games)
    newest, oldest = games[0], games[-1]
    rating_now = newest["rating_before"] + newest["rating_delta"]
    lines = [
        f"ランク戦 {n} 試合（{oldest['played_at']} 〜 {newest['played_at']}、時刻は RiichiLab の表示のまま）",
        "順位: " + "・".join(f"{r}位 {ranks[r]}回（{100 * ranks[r] / n:.0f}%）" for r in range(1, players + 1)),
        f"平均順位 {sum(g['rank'] for g in games) / n:.2f}・平均持ち点 {sum(g['score'] for g in games) / n:.0f}",
        f"レーティング {oldest['rating_before']} → {rating_now}",
    ]
    dc = sum(1 for g in games if g.get("is_disconnected"))
    pen = sum(1 for g in games if g.get("is_penalized"))
    lines.append(f"切断 {dc} 回・ペナルティ {pen} 回" + ("（bot.log と Actions のログを確かめてください）" if dc or pen else ""))
    return lines


def load_versions(path):
    """版の記録（CSV: since,label,note）を、切り替えた時刻の古い順に返す。"""
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("since") or "").strip() and not r["since"].startswith("#")]
    return sorted(((r["since"].strip(), r["label"].strip()) for r in rows), key=lambda v: v[0])


def version_of(played_at, versions):
    label = "（記録より前）"
    for since, name in versions:
        if played_at >= since:
            label = name
    return label


def version_lines(rows, versions):
    groups = {}
    for g in rows:
        if g.get("game_type") == "ranked":
            groups.setdefault(version_of(g["played_at"], versions), []).append(g)
    lines = []
    for name, _ in [(n, 0) for _, n in versions] + [("（記録より前）", 0)]:
        games = groups.pop(name, [])
        if not games:
            continue
        n = len(games)
        mean = sum(g["rank"] for g in games) / n
        se = (sum((g["rank"] - mean) ** 2 for g in games) / max(n - 1, 1) / n) ** 0.5
        fourth = sum(1 for g in games if g["rank"] == g["player_count"])
        lines.append(f"{name}: {n} 試合・平均順位 {mean:.2f} ± {se:.2f}・4位率 {100 * fourth / n:.0f}%"
                     f"・平均持ち点 {sum(g['score'] for g in games) / n:.0f}")
    return lines


def to_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def collect_logs(rows, out, limit, get=fetch):
    """直近 limit 局の牌譜を取り（取ってあるものは使い回す）、打ち方を集計する。"""
    stats, failed = new_stats(), []
    for g in [r for r in rows if r.get("game_type") == "ranked"][:limit]:
        path = out / "games" / f"{g['game_id']}.jsonl.gz"
        try:
            if not path.exists():
                write_atomic(path, get(game_log_url(g["game_id"], g["played_at"])))
            events = read_events(path.read_bytes())
            if not is_complete(events):
                raise ValueError("牌譜が途中で切れています")
        except Exception as e:  # 1局の失敗で全体を止めない
            failed.append((g["game_id"], str(e)))
            continue
        add_play_stats(stats, events, g["seat"])
    return stats, failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot-id", type=int, required=True, help="RiichiLab のボットID（数字）")
    ap.add_argument("--max-games", type=int, default=1000, help="取る対局の最大数（初期値 1000）")
    ap.add_argument("--since", help="この日付（YYYY-MM-DD）以降の対局だけを集計する")
    ap.add_argument("--logs", type=int, default=0, help="直近この数の牌譜も取って打ち方を集計する")
    ap.add_argument("--versions", type=Path, help="モデルの版の記録（CSV: since,label,note）。版ごとに分けて集計する")
    ap.add_argument("--out", type=Path, help="保存先（初期値 data/history/<ボットID>）")
    args = ap.parse_args(argv)

    out = args.out or Path(__file__).resolve().parents[1] / "data" / "history" / str(args.bot_id)
    rows, total = get_history(args.bot_id, args.max_games)
    write_atomic(out / "history.json", json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    write_atomic(out / "history.csv", to_csv(rows))
    print(f"{len(rows)} / {total} 試合を取りました → {out}")

    if args.since:
        rows = [g for g in rows if g["played_at"][:10] >= args.since]
    for line in summary_lines(rows):
        print(line)

    if args.versions:
        print("--- モデルの版ごと ---")
        for line in version_lines(rows, load_versions(args.versions)):
            print(line)

    if args.logs:
        stats, failed = collect_logs(rows, out, args.logs)
        print("--- 打ち方（牌譜から集計）---")
        for line in stats_lines(stats):
            print(line)
        for gid, err in failed:
            print(f"牌譜を読めなかった対局: {gid}（{err}）")


if __name__ == "__main__":
    main()
