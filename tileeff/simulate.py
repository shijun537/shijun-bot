"""一人麻雀でテンパイ・和了の速さを見積もる（実験的）。

Mizukami & Tsuruoka (2015) や Kurita & Hoki (2021) のように、
「自分だけがツモって切る」と考えて、残りの巡目のうちにテンパイ・和了できる確率を数えます。
見えていない牌をランダムに並べた山から引き、毎巡「向聴数を下げ、受け入れがいちばん広くなる牌」を切ります。

割り切っていること:
  - 役・点数・ドラ・相手の和了や鳴きは見ません（和了は形だけ）
  - 見えていない牌は全部自分が引く可能性があるものとして、同じ確率で並べます
  - 自分の打牌方針は受け入れ最大の貪欲法なので、本当の最善より少し低めに出ます
計算が重いので、牌譜の大量処理より、アプリで1局面を詳しく見るときに使う想定です。
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional, Sequence

from .efficiency import Analyzer
from .shanten import _check, _visible_ok
from .tiles import N_TILES


@dataclass
class SpeedEstimate:
    tenpai_rate: float      # 残りの巡目のうちにテンパイできた割合
    win_rate: float         # 残りの巡目のうちに和了の形になった割合（ツモのみ）
    mean_tenpai_turn: Optional[float]  # テンパイできたときの平均巡数
    trials: int
    draws: int


def _choose_discard(an: Analyzer, hand: list) -> int:
    best = None
    best_key = None
    for d in range(N_TILES):
        if hand[d] == 0:
            continue
        hand[d] -= 1
        s = an.shanten(hand)
        if best_key is None or s <= best_key[0]:
            u = an.ukeire(hand, base_shanten=s).total
            key = (s, -u, d)
            if best_key is None or key < best_key:
                best, best_key = d, key
        hand[d] += 1
    return best


def estimate_speed(counts: Sequence[int], melds: int = 0, visible: Optional[Sequence[int]] = None,
                   draws: int = 12, trials: int = 200, seed: Optional[int] = 0,
                   forms: str = "all") -> SpeedEstimate:
    """13枚（副露込み）の手から、あと draws 回ツモる間にテンパイ・和了する確率を見積もる。"""
    _check(counts, melds)
    if sum(counts) + 3 * melds != 13:
        raise ValueError("estimate_speed() は13枚の手に使います")
    _visible_ok(counts, visible)
    vis = list(visible) if visible is not None else [0] * N_TILES
    an = Analyzer(melds, vis, forms)
    pool = []
    for t in range(N_TILES):
        pool.extend([t] * max(0, 4 - counts[t] - vis[t]))
    rng = random.Random(seed)
    tenpai = 0
    win = 0
    turn_sum = 0
    start = list(counts)
    start_s = an.shanten(start)
    for _ in range(trials):
        hand = list(start)
        wall = pool[:]
        rng.shuffle(wall)
        reached = 0 if start_s == 0 else None
        for i in range(min(draws, len(wall))):
            hand[wall[i]] += 1
            if an.shanten(hand) == -1:
                win += 1
                if reached is None:
                    reached = i + 1
                break
            d = _choose_discard(an, hand)
            hand[d] -= 1
            if reached is None and an.shanten(hand) == 0:
                reached = i + 1
        if reached is not None:
            tenpai += 1
            turn_sum += reached
    return SpeedEstimate(
        tenpai_rate=tenpai / trials,
        win_rate=win / trials,
        mean_tenpai_turn=(turn_sum / tenpai) if tenpai else None,
        trials=trials,
        draws=draws,
    )
