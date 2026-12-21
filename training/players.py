"""牌譜モデルの手本にする打ち手（ボット）を選ぶ（--learn-from ucb）。torch も riichienv も使いません。

選び方（holojan/imitation-filter-plan.md・opponent-pool-plan.md の推奨）:
  学習に使う日の牌譜（tools/build_dataset.py が <日付>/games.json に写した対局の情報）で、打ち手ごとに
  平均順位・標準誤差・上限（平均 + 1.96 × 標準誤差）を出し、
    局数が min_games 以上、上限が ucb_max 以下、外す打ち手（exclude_ids・exclude_name）でない
  打ち手の席だけを手本にする。切断・罰則のついた席は使わない。

外す打ち手（Miai 系・pxr など）は、ライセンスのために手本から外す（NOTICE.md）。名簿は使う日の範囲ごとに作り直す:
同じボット ID のまま中身が変わることがあり、新しい派生のボットも出てくるため。
選んだ結果は players.json に書き、外した打ち手の手本の席が 0 であることを確かめる（0 でなければ止める）。
"""

import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


def seat_ok(p):
    return not (p.get("is_disconnected") or p.get("is_penalized"))


def load_games(data_dir):
    """data_dir の下の <日付>/games.json から4人打ちの対局を集める。{game_uuid: [席0〜3の情報]}"""
    out = {}
    for gj in sorted(Path(data_dir).glob("**/games.json")):
        try:
            data = json.loads(gj.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        games = data.get("games", []) if isinstance(data, dict) else data
        for g in games:
            players = g.get("players") or []
            uid = g.get("game_uuid") or g.get("game_id")
            if uid and g.get("player_count", len(players)) == 4 and len(players) == 4:
                out[str(uid)] = sorted(players, key=lambda p: p["seat"])
    return out


def first_event(path):
    """牌譜の最初のイベント（start_game）。game_uuid と names を読むため。"""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.loads(f.readline() or "{}")


def game_of(path, games):
    """牌譜のファイルに当たる対局の情報（無ければ None）。start_game の game_uuid、無ければファイル名で引く。"""
    try:
        ev = first_event(path)
    except (OSError, ValueError):
        ev = {}
    uid = ev.get("game_uuid") or ev.get("game_id")
    players = games.get(str(uid)) if uid else None
    if players is None:
        players = games.get(Path(path).name.split(".", 1)[0])
    return players, ev.get("names")


def bot_table(players_by_file):
    """打ち手ごとの局数・平均順位・標準誤差・上限。"""
    ranks = defaultdict(list)
    for players in players_by_file:
        for p in players:
            if seat_ok(p):
                ranks[p["bot_id"]].append(p["rank"])
    table = {}
    for b, rs in ranks.items():
        n = len(rs)
        m = sum(rs) / n
        var = sum((r - m) ** 2 for r in rs) / max(n - 1, 1)
        se = math.sqrt(var / n)
        table[b] = {"n": n, "mean": m, "se": se, "ucb": m + 1.96 * se}
    return table


class PlayerSelector:
    """牌譜のファイル -> 手本にする席。作るときに全ファイルを1回ずつ読み、結果を持っておく（並列の読み込みにも渡せる）。"""

    def __init__(self, files, data_dir, ucb_max=2.50, min_games=200, exclude_ids=(), exclude_name=""):
        self.ucb_max, self.min_games = ucb_max, min_games
        games = load_games(data_dir)
        rx = re.compile(exclude_name, re.I) if exclude_name else None
        per_file, names, missing = {}, {}, 0
        for f in files:
            players, nm = game_of(f, games)
            if players is None:
                missing += 1
                continue
            per_file[str(f)] = players
            if nm and len(nm) == 4:
                for p in players:
                    names.setdefault(p["bot_id"], nm[p["seat"]])
        self.names = names
        self.unmatched = missing
        self.table = bot_table(per_file.values())
        self.excluded = {int(x) for x in exclude_ids}
        if rx:
            self.excluded |= {b for b, n in names.items() if rx.search(str(n))}
        self.selected = {b for b, s in self.table.items()
                         if s["n"] >= min_games and s["ucb"] <= ucb_max and b not in self.excluded}
        self.seats_of = {f: [p["seat"] for p in players if p["bot_id"] in self.selected and seat_ok(p)]
                         for f, players in per_file.items()}
        self._bot_of = {f: {p["seat"]: p["bot_id"] for p in players} for f, players in per_file.items()}

    def seats(self, path):
        """手本にする席。対局の情報が無い牌譜は使わない（空）。"""
        return self.seats_of.get(str(path), [])

    def seat_counts(self, files):
        """手本にする席の数を打ち手ごとに。"""
        c = Counter()
        for f in files:
            for s in self.seats(f):
                c[self._bot_of[str(f)][s]] += 1
        return c

    def check_excluded(self, files):
        """外した打ち手の手本の席が 0 か。0 でない打ち手の {bot_id: 席数} を返す（空なら良い）。"""
        c = self.seat_counts(files)
        return {b: n for b, n in c.items() if b in self.excluded}

    def report(self, train_files, valid_files):
        tc, vc = self.seat_counts(train_files), self.seat_counts(valid_files)
        rows = []
        for b, s in sorted(self.table.items(), key=lambda kv: kv[1]["ucb"]):
            rows.append({"bot_id": b, "name": self.names.get(b), "games": s["n"], "mean_rank": round(s["mean"], 4),
                         "ucb": round(s["ucb"], 4), "selected": b in self.selected, "excluded": b in self.excluded,
                         "train_seats": tc.get(b, 0), "valid_seats": vc.get(b, 0)})
        return {"rule": {"ucb_max": self.ucb_max, "min_games": self.min_games,
                         "excluded_ids": sorted(self.excluded)},
                "selected_bots": len(self.selected), "train_seats": sum(tc.values()), "valid_seats": sum(vc.values()),
                "files_without_game_info": self.unmatched, "excluded_with_seats": self.check_excluded(
                    list(train_files) + list(valid_files)), "bots": rows}
