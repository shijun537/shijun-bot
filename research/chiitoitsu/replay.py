"""MJAI の牌譜を1局ずつ再生し、各イベントの「直前の状態」を渡す（標準ライブラリだけ。riichienv は要りません）。

状態は research/tile_efficiency/replay.py の Kyoku（全員の手牌・河・副露・立直・見えている牌）に、
山の残り枚数とイベントの番号を足したもの。
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.tile_efficiency.replay import DRAGONS, Kyoku  # noqa: E402
from tileeff.tiles import mjai_to_tile  # noqa: E402

LIVE_WALL = 70   # 配牌のあとに引ける牌（136 − 王牌14 − 配牌52）


def read_events(path):
    data = Path(path).read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def game_id(events, path=None):
    for e in events:
        if e.get("type") == "start_game":
            gid = e.get("game_uuid") or e.get("game_id")
            if gid:
                return str(gid)
            break
    return Path(path).name.split(".", 1)[0] if path else ""


def yakuhai_of(k, seat):
    return set(DRAGONS) | {k.bakaze, k.jikaze[seat]}


def red_kinds(k, seat):
    """手牌にある赤5の種類（5m=4, 5p=13, 5s=22）。"""
    return [t for t in (4, 13, 22) if k.reds[seat][t] > 0]


def walk(events):
    """(Kyoku, 局の番号, イベント) を、そのイベントを当てる前の状態で順に返す。

    Kyoku には次を足す: k.draws（その局で引いた回数）、k.wall（山の残りの目安 = 70 − 引いた回数）、
    k.dahai_n[seat]（その席のその局での打牌の回数。立直後の打牌も数える）、k.river_seq（席ごとの河の順番）、
    k.start（start_kyoku のイベント）。
    """
    k = None
    kyoku_no = -1
    for e in events:
        t = e.get("type")
        if t == "start_kyoku":
            if len(e.get("tehais") or []) != 4:
                k = None
                continue
            k = Kyoku(e)
            k.start = e
            k.draws = 0
            k.wall = LIVE_WALL
            k.dahai_n = [0] * 4
            k.river_seq = [[] for _ in range(4)]   # 河（順番どおり）: [牌の番号, 立直の宣言牌か]
            kyoku_no += 1
            yield k, kyoku_no, e
            continue
        if k is None:
            continue
        yield k, kyoku_no, e
        _apply(k, e)
        if t in ("hora", "ryukyoku", "end_kyoku"):
            if t == "end_kyoku":
                k = None


def _apply(k, e):
    """イベントを状態に当てる（research/tile_efficiency/replay.py の decisions と同じ当て方）。"""
    t = e.get("type")
    a = e.get("actor")
    if t == "tsumo":
        k.draws += 1
        k.wall = LIVE_WALL - k.draws
        if e.get("pai", "?") != "?":
            k.hands[a][mjai_to_tile(e["pai"])] += 1
            if e["pai"].endswith("r"):
                k.reds[a][mjai_to_tile(e["pai"])] += 1
        else:
            k.hidden[a] = True
    elif t == "dahai":
        tile = mjai_to_tile(e["pai"])
        if not k.hidden[a]:
            k.hands[a][tile] -= 1
            if e["pai"].endswith("r"):
                k.reds[a][tile] -= 1
        k.river[a].add(tile)
        k.visible[tile] += 1
        k.discards[a] += 1
        k.dahai_n[a] += 1
        k.river_seq[a].append([tile, bool(k.declaring[a])])
        k.safe[a].add(tile)
        for s in range(4):
            if k.riichi[s]:
                k.safe[s].add(tile)
    elif t == "reach":
        k.declaring[a] = True
    elif t == "reach_accepted":
        k.riichi[a] = True
        k.declaring[a] = False
    elif t in ("chi", "pon", "daiminkan"):
        for p in e["consumed"]:
            tt = mjai_to_tile(p)
            k.hands[a][tt] -= 1
            k.reds[a][tt] -= p.endswith("r")
            k.meld_reds[a] += p.endswith("r")
            k.visible[tt] += 1
            k.meld_tiles[a].append(tt)
        k.meld_tiles[a].append(mjai_to_tile(e["pai"]))
        k.meld_reds[a] += e["pai"].endswith("r")
        k.melds[a] += 1
        k.open_melds[a] = True
    elif t == "ankan":
        for p in e["consumed"]:
            tt = mjai_to_tile(p)
            k.hands[a][tt] -= 1
            k.reds[a][tt] -= p.endswith("r")
            k.meld_reds[a] += p.endswith("r")
            k.visible[tt] += 1
            k.meld_tiles[a].append(tt)
        k.melds[a] += 1
    elif t == "kakan":
        tt = mjai_to_tile(e["pai"])
        k.hands[a][tt] -= 1
        k.reds[a][tt] -= e["pai"].endswith("r")
        k.meld_reds[a] += e["pai"].endswith("r")
        k.visible[tt] += 1
        k.meld_tiles[a].append(tt)
    elif t == "dora":
        k._add_dora(e.get("dora_marker"))
