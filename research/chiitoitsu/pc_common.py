"""PC で使う共通の部分（riichienv が要る）。牌譜の場面を riichienv の Observation に引き当てる。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def counts136(tiles):
    c = [0] * 34
    for t in tiles:
        c[int(t) // 4] += 1
    return c


def discard_steps(path):
    """1半荘の牌譜から {(局の番号, 席): [(obs, act), ...打牌の判断だけ, 順番どおり]} を作る。"""
    from build_dataset import _kyokus
    from riichienv import ActionType
    out = {}
    for ky, kyoku in enumerate(_kyokus(path)):
        for seat in range(4):
            lst = []
            for obs, act in kyoku.steps(seat):
                if act.action_type == ActionType.DISCARD:
                    lst.append((obs, act))
            out[(ky, seat)] = lst
    return out


def find_obs(steps, rec):
    """場面の記録 rec に当たる (obs, act) を探す。打牌の順番で引き、手牌と切った牌が合うかを確かめる。

    合わなければ、同じ局・同じ席の中で手牌と切った牌が同じ判断を探す（1つだけなら使う）。見つからなければ None。
    """
    lst = steps.get((rec["ky"], rec["seat"]), [])

    def ok(pair):
        obs, act = pair
        return counts136(obs.hand) == rec["hand"] and int(act.tile) // 4 == rec["act"]
    i = rec["dahai_n"]
    if i < len(lst) and ok(lst[i]):
        return lst[i]
    hits = [p for p in lst if ok(p)]
    return hits[0] if len(hits) == 1 else None
