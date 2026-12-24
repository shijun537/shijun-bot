"""通常の手と七対子を分けて、打牌ごとの向聴数と受け入れを出す（標準ライブラリと tileeff だけ。riichienv は要りません）。

用語（計画 13.2 と chiitoitsu-decisions の 4.2 の定義）:
  通常の手の最善の集まり: 打ったあとの通常の手の向聴数が最も小さく、その中で受け入れが最も多い打牌（並べば全部）
  七対子の最善の集まり:   同じく七対子の向聴数 → 七対子の受け入れの順
  七対子側の打牌（4.2）:  七対子の最善の集まりに入り、通常の手の最善の集まりに入らない打牌。
                          2つの集まりが同じ局面では数えない（None を返す）
  七対子寄りの打牌（13.2）: 打ったあと七対子の向聴数は保つが、通常の手の向聴数が、
                          通常の手で最も良い打牌より悪くなる打牌

受け入れの数え方: 見えていない枚数（4 − 自分の手 − 見えている牌 − この打牌）。
打った牌は自分の河に出るので見えている牌に足す（tileeff の Analyzer と同じ）。
七対子の受け入れは、引くと七対子の向聴数が下がる牌の残り枚数の合計（同じ牌4枚は対子2組と数えない）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tileeff import Analyzer  # noqa: E402
from tileeff.shanten import replacement_chiitoitsu, replacement_kokushi, replacement_regular  # noqa: E402

N = 34
YAOCHU = (0, 8, 9, 17, 18, 26) + tuple(range(27, 34))


def regular_shanten(counts, melds=0):
    """通常の手（4面子1雀頭）だけの向聴数。−1 = 和了形。"""
    return replacement_regular(counts, melds, None) - 1


def chiitoi_shanten(counts):
    """七対子だけの向聴数（副露なしのときだけ意味がある）。"""
    return replacement_chiitoitsu(counts) - 1


def kokushi_shanten(counts):
    return replacement_kokushi(counts) - 1


def all_shanten(counts, melds=0):
    """riichienv の calculate_shanten と同じ「3つの形のうち最も小さい向聴数」（副露ありは通常の手だけ）。"""
    r = regular_shanten(counts, melds)
    if melds == 0:
        r = min(r, chiitoi_shanten(counts), kokushi_shanten(counts))
    return r


def pair_count(counts):
    """対子の数（2枚以上ある種類の数。4枚は1組と数える）。"""
    return sum(1 for c in counts if c >= 2)


def _remaining(hand13, visible, discard):
    rem = [4 - hand13[t] - visible[t] - (1 if t == discard else 0) for t in range(N)]
    return [max(0, r) for r in rem]


def chiitoi_ukeire(hand13, remaining):
    """13枚の手で、引くと七対子の向聴数が下がる牌の残り枚数の合計。"""
    base = chiitoi_shanten(hand13)
    total = 0
    for t in range(N):
        if remaining[t] <= 0:
            continue
        hand13[t] += 1
        if chiitoi_shanten(hand13) < base:
            total += remaining[t]
        hand13[t] -= 1
    return total


def route_table(hand14, visible=None):
    """14枚（副露なし）の手で、打てる牌の種類ごとに通常の手と七対子の向聴数・受け入れを出す。

    visible: 見えている牌（河・副露・ドラ表示牌。自分の手は含めない）の枚数34個。None なら全部0。
    返り値: [{"tile", "reg_sh", "reg_uk", "chi_sh", "chi_uk"}, ...]（牌の番号順）
    """
    if len(hand14) != N or sum(hand14) != 14:
        raise ValueError("hand14 は副露なしの14枚（長さ34の枚数）にしてください")
    vis = [min(v, 4 - h) for v, h in zip(visible or [0] * N, hand14)]
    reg = {o.discard: o for o in Analyzer(0, vis, forms="regular").discards(list(hand14), depth=1)}
    rows = []
    for t in range(N):
        if hand14[t] == 0:
            continue
        h13 = list(hand14)
        h13[t] -= 1
        rows.append({"tile": t, "reg_sh": reg[t].shanten, "reg_uk": reg[t].ukeire.total,
                     "chi_sh": chiitoi_shanten(h13), "chi_uk": chiitoi_ukeire(h13, _remaining(h13, vis, t))})
    return rows


def _best(rows, sh, uk):
    m = min(r[sh] for r in rows)
    keep = [r for r in rows if r[sh] == m]
    u = max(r[uk] for r in keep)
    return {r["tile"] for r in keep if r[uk] == u}


def best_sets(rows):
    """(通常の手の最善の集まり, 七対子の最善の集まり)。"""
    return _best(rows, "reg_sh", "reg_uk"), _best(rows, "chi_sh", "chi_uk")


def chiitoi_side(rows):
    """4.2 の「七対子側の打牌」の集まり。2つの最善の集まりが同じなら None（その局面は数えない）。"""
    reg, chi = best_sets(rows)
    if reg == chi:
        return None
    return chi - reg


def chiitoi_lean(rows):
    """13.2 の「七対子寄りの打牌」の集まり（空のこともある）。"""
    chi_min = min(r["chi_sh"] for r in rows)
    reg_min = min(r["reg_sh"] for r in rows)
    return {r["tile"] for r in rows if r["chi_sh"] == chi_min and r["reg_sh"] > reg_min}


def value_tiles(dora=(), yakuhai=(), red_kinds=()):
    """ドラ・赤5・役牌の種類の集まり（残した牌の分け方に使う）。"""
    return set(dora) | set(yakuhai) | set(red_kinds)


def lean_kind(rows, lean, values):
    """七対子寄りの打牌が「価値のある牌を残すため」か。

    通常の手の最善の打牌（七対子寄りの打牌の代わりに切るはずだった牌）が全部ドラ・赤・役牌なら "value"
    （それを残すための打牌で、人でも打つ）、そうでなければ "plain"。lean が空なら None。
    """
    if not lean:
        return None
    reg, _ = best_sets(rows)
    return "value" if reg and all(t in values for t in reg) else "plain"


def turn_bucket(turn):
    """巡目の層（4.2）: 自分の何回目の打牌か。"""
    return "1-6" if turn <= 6 else "7-12" if turn <= 12 else "13-"


def classify(hand14, visible=None):
    """1つの局面のまとめ。測りの道具はこれを使う。"""
    rows = route_table(hand14, visible)
    reg_best, chi_best = best_sets(rows)
    reg14, chi14 = regular_shanten(hand14), chiitoi_shanten(hand14)
    return {
        "pairs": pair_count(hand14),
        "reg_sh14": reg14, "chi_sh14": chi14,
        "cmp": "<" if chi14 < reg14 else "=" if chi14 == reg14 else ">",   # 七対子の向聴数と通常の手の向聴数
        "rows": rows,
        "reg_best": sorted(reg_best), "chi_best": sorted(chi_best),
        "side": None if reg_best == chi_best else sorted(chi_best - reg_best),
        "lean": sorted(chiitoi_lean(rows)),
        "kinds": len(rows),
    }
