"""pxr-mahjong の判断を RiichiLab の request_action につなぐ部分。

RiichiLab は request_action に、その席から見た盤面（riichienv の Observation を
base64 にしたもの）を "observation" として付けてきます。これを pxr に渡すと、
合法手が1つ返ってきます。

pxr は「その席の判断を、対局の最初から順番にすべて見る」ことで盤面を覚えていきます。
そのため、このクラスは対局ごとに受け取ったイベントの記録を持っておき、
pxr が途中でエラーになったときは、記録を最初から流し直して立て直します。

このファイルは pxr を呼ぶだけで、通信もタイムアウトも扱いません（bot.py の役目）。
pxr の呼び出しは、必ず同じ1本のスレッドから順番に行ってください。
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field

log = logging.getLogger("shijun-bot.pxr")

START_GAME_LINE = '{"type":"start_game"}'
MAX_ERRORS = 3   # pxr がこの回数続けてエラーになったら、その対局ではもう使わない


class PxrResting(Exception):
    """この対局では pxr を使わないことにした（呼ぶ側はツモ切りで返す）。"""


@dataclass
class _Decision:
    """pxr の act_batch が受け取る形（yamawake の Decision のうち、pxr が使う所だけ）。"""
    game: int
    seat: int
    obs: object
    extra: dict = field(default_factory=dict)


def _is_start_game(line: str) -> bool:
    try:
        return json.loads(line).get("type") == "start_game"
    except (ValueError, AttributeError):
        return False


class PxrAgent:
    """pxr-mahjong のプレイヤーを1つ持ち、1対局ずつ判断させる。"""

    def __init__(self, weights=None, device="cpu", threads=None):
        import pxr_mahjong as pxr
        import riichienv

        self._rv = riichienv
        self.player = pxr.load(weights, device=device, threads=threads)
        self._game = 0            # pxr に渡す対局の番号（対局ごとに1つ増やす）
        self._history: list[str] = []   # この対局で pxr に渡すべきイベントの全記録
        self._need_replay = False  # pxr の状態が記録とずれたら True（エラー・判断の飛ばし）
        self._lock = threading.Lock()  # 記録は通信側のスレッドからも触るので鍵をかける
        self._errors = 0           # 続けてエラーになった回数
        self._resting = False      # True ならこの対局では pxr を使わない

    def describe(self) -> dict:
        return self.player.describe()

    # ---- 対局の区切り ----
    def new_game(self) -> None:
        """start_game を受け取ったら呼ぶ。前の対局の状態を捨てる。"""
        self._end_current()
        with self._lock:
            self._game += 1
            self._history = []
            self._need_replay = False
            self._errors = 0
            self._resting = False

    def end_game(self) -> None:
        """end_game を受け取ったら呼ぶ。"""
        self._end_current()

    def _end_current(self) -> None:
        try:
            self.player.end_game(self._game)
        except Exception:  # 片付けの失敗は対局に関係しないので記録だけ
            log.debug("pxr の end_game で例外", exc_info=True)

    def _record(self, obs) -> list[str]:
        """observation の新しいイベントを記録に足して返す（鍵をかけて呼ぶ）。"""
        lines = list(obs.new_events())
        # pxr は対局の始まり（start_game）から見ている必要がある。
        # サーバーの最初の observation に start_game が無かったときは補う。
        if not self._history and not any(_is_start_game(x) for x in lines):
            lines.insert(0, START_GAME_LINE)
        self._history.extend(lines)
        return lines

    def skip(self, observation_b64: str) -> None:
        """pxr に聞かずに返事をした手（前の判断がまだ終わっていなかったとき）を記録だけする。

        pxr はこの手のイベントを見ていないので、次の判断で記録から立て直させる。
        通信側のスレッドから呼んでよい。
        """
        obs = self._read(observation_b64)
        with self._lock:
            self._record(obs)
            self._need_replay = True

    def _read(self, observation_b64: str):
        """observation を読む。読めなければ、その手のイベントが記録から抜けて pxr を
        立て直せなくなるので、この対局では pxr を休ませる。"""
        try:
            return self._rv.Observation.deserialize_from_base64(observation_b64)
        except Exception:
            self._rest("observation を読めませんでした")
            raise

    def _rest(self, why: str) -> None:
        with self._lock:
            already = self._resting
            self._resting = True
        if not already:
            log.warning("%s。この対局の残りはツモ切りで打ちます", why)

    # ---- 1手の判断 ----
    def decide(self, observation_b64: str) -> dict:
        """observation（base64）から、pxr が選んだ手を MJAI の dict で返す。

        失敗したら例外を投げる（呼ぶ側がツモ切りに切り替える）。
        例外のあとも、次の手で記録を流し直して pxr を立て直す。
        """
        if self._resting:
            raise PxrResting()
        obs = self._read(observation_b64)
        with self._lock:
            lines = self._record(obs)
            replay = self._need_replay
            self._need_replay = False
            feed = list(self._history) if replay else lines
            game = self._game

        if replay:
            # 状態が記録とずれたので、この対局の記録を最初から渡し直す
            log.info("pxr の状態を対局の始めから立て直します（%d イベント）", len(feed))
            self._end_current()

        d = _Decision(game, obs.player_id, obs, {"new_events": feed})
        try:
            action = self.player.act_batch([d])[0]
        except BaseException:
            # pxr は自分の状態を全部捨てている。次の手で記録から立て直す
            with self._lock:
                self._need_replay = True
                self._errors += 1
                errors = self._errors
            if errors >= MAX_ERRORS:
                self._rest(f"pxr が {errors} 回続けてエラーになりました")
            raise
        self._errors = 0

        ev = action.to_mjai()
        ev = dict(json.loads(ev) if isinstance(ev, str) else ev)
        ev.setdefault("actor", obs.player_id)
        if ev.get("type") == "dahai":
            ev["tsumogiri"] = obs.drawn_tile is not None and action.tile == obs.drawn_tile
        return ev


# ---- MJAI の手を possible_actions の中から探す ----

def _key(a: dict):
    """手が同じかどうかを比べるための鍵（tsumogiri と actor は比べない）。"""
    consumed = a.get("consumed")
    return (
        a.get("type"),
        a.get("pai"),
        tuple(sorted(consumed)) if isinstance(consumed, list) else None,
        a.get("target"),
    )


def _compatible(a: dict, b: dict) -> bool:
    for k in ("pai", "target"):
        if k in a and k in b and a[k] != b[k]:
            return False
    ca, cb = a.get("consumed"), b.get("consumed")
    return not (isinstance(ca, list) and isinstance(cb, list) and sorted(ca) != sorted(cb))


def match_possible(move: dict, possible_actions: list) -> dict | None:
    """pxr の手と同じものを possible_actions から探して、その候補（の写し）を返す。

    見つからなければ None。返すのは必ずサーバーが示した候補そのものなので、
    反則になる形の返事は作らない。
    """
    cands = [a for a in possible_actions if isinstance(a, dict)]
    want = _key(move)
    hits = [a for a in cands if _key(a) == want]
    if not hits:
        # 書き方の違い（片方にだけ pai や target がある、など）を許して探し直す。
        # 同じ種類で、両方に書かれている項目がすべて一致する候補が1つだけなら、それを使う。
        hits = [a for a in cands if a.get("type") == move.get("type") and _compatible(a, move)]
        if len(hits) != 1:
            return None
    if len(hits) > 1 and "tsumogiri" in move:
        for a in hits:
            if a.get("tsumogiri") == move["tsumogiri"]:
                return dict(a)
    return dict(hits[0])
