"""RiichiLab の公開データ（対局履歴・牌譜）を読むための共通部品。標準ライブラリだけで動きます。

トークンは使いません。どれも誰でも見られる公開の URL です。
  - 対局履歴: https://api.riichi.dev/api/v1/bots/<ボットID>/games
  - 1局ごとの牌譜（MJAI、gzip の JSONL）: https://logs.riichi.dev/mjai-logs/YYYY/MM/DD/<game_id>.jsonl.gz
  - 日ごとのまとめ（ZIP）の一覧: https://logs.riichi.dev/archives/mjai/v1/latest.json

この API と URL の形は、RiichiLab の公式ドキュメントには載っていません。
lisbun/lisjong-arena（MIT）の docs/riichilab-self-history.md の記述と、実際の応答（2026-12-20 確認）を
もとにしています。コードはこのリポジトリ用に書いたもので、他のリポジトリからの写しではありません。
RiichiLab 側の変更で動かなくなることがあります。

2026-12-13 00:00 UTC 以降に終わった対局の牌譜は CC BY 4.0 です。配ったり作り変えたものを公開したりするときは、
「RiichiLab (riichi.dev)」の名前、ライセンスへのリンク、変更点を書く必要があります（https://riichi.dev/terms）。
それより前の牌譜は、個人の非商用の研究にしか使えず、再配布もできません。
"""

import gzip
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.riichi.dev/api/v1"
GAME_LOGS = "https://logs.riichi.dev/mjai-logs"
ARCHIVES = "https://logs.riichi.dev"
ARCHIVE_INDEX = ARCHIVES + "/archives/mjai/v1/latest.json"

# CC BY 4.0 になるのは、この時刻以降に終わった対局（UTC）
CC_BY_SINCE = "2026-12-13"

ATTRIBUTION = """\
# 牌譜の出典

このフォルダの牌譜は RiichiLab (https://riichi.dev) が公開しているものです。
- ライセンス: CC BY 4.0（https://creativecommons.org/licenses/by/4.0/）
- 対象: 2026-12-13 00:00 UTC 以降に終わった対局（https://riichi.dev/terms）
- 変更点: {changes}

公開・再配布するときは、上の出典・ライセンス・変更点をそのまま添えてください。
"""

USER_AGENT = "shijun-bot-tools/1.0"


def fetch(url, timeout=60, tries=5):
    """URL を取ってきてバイト列で返す。混んでいるときは待ってやり直す（最大 tries 回）。"""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as res:
                return res.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404) or attempt == tries - 1:
                raise
            wait = max(2 ** attempt, float(e.headers.get("Retry-After") or 0))
        except (OSError, TimeoutError):
            if attempt == tries - 1:
                raise
            wait = 2 ** attempt
        time.sleep(wait)


def fetch_json(url, **kw):
    return json.loads(fetch(url, **kw))


def write_atomic(path, data):
    """途中で止まっても壊れたファイルが残らないように、別名で書いてから置き換える。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    os.replace(tmp, path)


def game_log_url(game_id, played_at):
    """played_at（例 '2026-12-15 14:59:03'）の日付で、1局ぶんの牌譜の URL を作る。"""
    day = played_at[:10].replace("-", "/")
    return f"{GAME_LOGS}/{day}/{urllib.parse.quote(game_id)}.jsonl.gz"


def read_events(data):
    """gzip でも素の JSONL でも、MJAI のイベントの list にして返す。"""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def players_of(events):
    """最初の start_kyoku の配牌の数で、何人打ちかを返す（分からなければ 0）。"""
    for e in events:
        if e.get("type") == "start_kyoku":
            return len(e.get("tehais") or [])
    return 0


def is_complete(events):
    return bool(events) and events[0].get("type") == "start_game" and events[-1].get("type") == "end_game"


# --- 1人ぶんの打ち方の集計 -----------------------------------------------------

CALLS = ("chi", "pon", "daiminkan")


def new_stats():
    return {"games": 0, "kyoku": 0, "win": 0, "tsumo": 0, "deal_in": 0, "riichi": 0,
            "call_kyoku": 0, "draw": 0, "win_points": 0, "deal_in_points": 0}


def add_play_stats(stats, events, seat):
    """1対局ぶんの牌譜から、seat 番の席の和了・放銃・立直・副露を数えて stats に足す。"""
    stats["games"] += 1
    in_kyoku = called = False
    for e in events:
        t = e.get("type")
        if t == "start_kyoku":
            stats["kyoku"] += 1
            in_kyoku, called = True, False
        elif not in_kyoku:
            continue
        elif t == "reach" and e.get("actor") == seat:
            stats["riichi"] += 1
        elif t in CALLS and e.get("actor") == seat and not called:
            stats["call_kyoku"] += 1
            called = True
        elif t == "hora":
            deltas = e.get("deltas") or []
            gain = deltas[seat] if len(deltas) > seat else 0
            if e.get("actor") == seat:
                stats["win"] += 1
                stats["win_points"] += gain
                if e.get("target") == seat:
                    stats["tsumo"] += 1
            elif e.get("target") == seat and e.get("actor") != seat:
                stats["deal_in"] += 1
                stats["deal_in_points"] += -gain
        elif t == "ryukyoku":
            stats["draw"] += 1
        elif t == "end_kyoku":
            in_kyoku = False
    return stats


def stats_lines(s):
    """集計を人が読む形にする。"""
    k = s["kyoku"] or 1

    def pct(n):
        return f"{100 * n / k:.1f}%"

    lines = [
        f"対象: {s['games']} 対局・{s['kyoku']} 局",
        f"和了率 {pct(s['win'])}（うちツモ {s['tsumo']} 回）・放銃率 {pct(s['deal_in'])}"
        f"・立直率 {pct(s['riichi'])}・副露率 {pct(s['call_kyoku'])}・流局 {pct(s['draw'])}",
    ]
    if s["win"]:
        lines.append(f"平均の和了点 {s['win_points'] / s['win']:.0f} 点")
    if s["deal_in"]:
        lines.append(f"平均の放銃点 {s['deal_in_points'] / s['deal_in']:.0f} 点")
    return lines


def default_archives_dir() -> Path:
    """牌譜の ZIP の置き場所: 環境変数 MAHJONG_LOGS_DIR があればそこ、無ければ data/riichilab/archives。"""
    env = os.environ.get("MAHJONG_LOGS_DIR", "").strip()
    return Path(env).expanduser() if env else Path(__file__).resolve().parents[1] / "data" / "riichilab" / "archives"
