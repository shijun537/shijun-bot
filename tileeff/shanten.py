"""向聴数の計算。

定義（Cryolite「結局のところ，麻雀における向聴数とは…」2025 にならいます）:
  置換数 r = 手牌を和了形にするのに、最少で何枚の牌を引いてくる必要があるか
  向聴数   = r − 1
和了形なら −1、テンパイなら 0 です。13枚でも14枚でも、副露していても同じ定義で数えます。

計算の仕方（和了形までの距離で測る方式。tomohxx 氏の考え方として知られるもの）:
  1. 萬子・筒子・索子・字牌の4つに分け、それぞれについて
     「面子 m 個と雀頭 p 個（m=0〜4, p=0〜1）の完成形のうち、いちばん近いものまで何枚足りないか」
     を、あり得る完成形を全部並べて数えます（数牌は約2.2万通り、numpy で一度に比べます）。
     結果はその色の並びごとに覚えておくので、同じ並びは2回目から表を引くだけです。
  2. 4色の結果を、面子の合計が (4 − 副露数)、雀頭がちょうど1つになるように組み合わせ、
     足りない枚数の合計がいちばん小さいものを置換数 r とします。

完成形の各牌は4枚までなので、「手牌に4枚ある牌の5枚目を待つ」形は数えません。
よく使われる「8 − 面子×2 − 搭子 …」の式（荒方式）はここで誤ることがあります。

strict=True のときは、さらに見えている牌（河・ドラ表示牌・他家の副露など）を考え、
もう山に残っていない牌を必要とする形を数えません（Yan, Li, Li 2021 の考え方）。
どの形も作れないときは IMPOSSIBLE（99）を返します。

このファイルは shijun-bot のために書いたもので、他のプロジェクトのコードは写していません。
"""
from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Optional, Sequence

import numpy as np

from .tiles import N_TILES, TERMINALS_HONORS

IMPOSSIBLE = 99
_INF = 1 << 20

# ---------------------------------------------------------------------------
# 1. 色ごとの完成形の一覧（起動時に1回だけ作る）
# ---------------------------------------------------------------------------


def _build_patterns(length: int, with_sequences: bool):
    """長さ length の色について、面子 m 個＋雀頭 p 個の完成形をすべて並べる。

    戻り値: (patterns, offsets)
      patterns: (N, length) の int16 配列。(m, p) の順（m*2+p の小さい順）に並ぶ
      offsets:  長さ10。(m, p) の形が patterns の何行目から始まるか
    """
    melds = []
    if with_sequences:
        for i in range(length - 2):
            v = [0] * length
            v[i] = v[i + 1] = v[i + 2] = 1
            melds.append(v)
    for i in range(length):
        v = [0] * length
        v[i] = 3
        melds.append(v)

    rows: list[tuple[int, ...]] = []
    offsets: list[int] = []
    for m in range(5):
        base = set()
        for comb in combinations_with_replacement(range(len(melds)), m):
            v = [0] * length
            for c in comb:
                for k in range(length):
                    v[k] += melds[c][k]
            if max(v, default=0) <= 4:
                base.add(tuple(v))
        with_pair = set()
        for v in base:
            for j in range(length):
                if v[j] + 2 <= 4:
                    w = list(v)
                    w[j] += 2
                    with_pair.add(tuple(w))
        for group in (base, with_pair):
            offsets.append(len(rows))
            rows.extend(sorted(group))
    return np.array(rows, dtype=np.int16), offsets


_NUM_PATTERNS, _NUM_OFFSETS = _build_patterns(9, with_sequences=True)
_HONOR_PATTERNS, _HONOR_OFFSETS = _build_patterns(7, with_sequences=False)

# (m, p) の形が1つも無い場合（字牌で面子5個など）に備え、各区間の長さを持っておく
_NUM_SIZES = np.diff(_NUM_OFFSETS + [len(_NUM_PATTERNS)])
_HONOR_SIZES = np.diff(_HONOR_OFFSETS + [len(_HONOR_PATTERNS)])

# 色ごとの結果の覚え書き。キーは (字牌か, 枚数の並び, 上限の並び or None)
_suit_cache: dict = {}
_SUIT_CACHE_LIMIT = 2_000_000


def _suit_distances(part: tuple, honor: bool, cap: Optional[tuple]) -> tuple:
    """1つの色について、(m, p) ごとの「足りない枚数」の最小値を返す（長さ10、m*2+p の順）。"""
    key = (honor, part, cap)
    hit = _suit_cache.get(key)
    if hit is not None:
        return hit
    patterns = _HONOR_PATTERNS if honor else _NUM_PATTERNS
    offsets = _HONOR_OFFSETS if honor else _NUM_OFFSETS
    sizes = _HONOR_SIZES if honor else _NUM_SIZES
    have = np.array(part, dtype=np.int16)
    cost = np.maximum(patterns - have, 0).sum(axis=1)
    if cap is not None:
        # 山に残っていない牌が要る形は作れない
        bad = (patterns > np.array(cap, dtype=np.int16)).any(axis=1)
        cost = np.where(bad, _INF, cost)
    out = []
    for i, start in enumerate(offsets):
        if sizes[i] == 0:
            out.append(_INF)
        else:
            out.append(int(cost[start:start + sizes[i]].min()))
    result = tuple(out)
    if len(_suit_cache) > _SUIT_CACHE_LIMIT:
        _suit_cache.clear()
    _suit_cache[key] = result
    return result


# ---------------------------------------------------------------------------
# 2. 4色の組み合わせ
# ---------------------------------------------------------------------------

_merge_cache: dict = {}


def _merge(a: tuple, b: tuple) -> tuple:
    """2つの色の結果を合わせる。結果も (m, p) ごとの最小値（長さ10）。"""
    key = (a, b)
    hit = _merge_cache.get(key)
    if hit is not None:
        return hit
    out = [_INF] * 10
    for ma in range(5):
        a0 = a[ma * 2]
        a1 = a[ma * 2 + 1]
        for mb in range(5 - ma):
            b0 = b[mb * 2]
            b1 = b[mb * 2 + 1]
            i = (ma + mb) * 2
            v = a0 + b0
            if v < out[i]:
                out[i] = v
            v = a1 + b0
            w = a0 + b1
            if w < v:
                v = w
            if v < out[i + 1]:
                out[i + 1] = v
    result = tuple(out)
    if len(_merge_cache) > _SUIT_CACHE_LIMIT:
        _merge_cache.clear()
    _merge_cache[key] = result
    return result


def _caps(counts: Sequence[int], visible: Optional[Sequence[int]]) -> list[Optional[tuple]]:
    """strict のときの「その牌を最大何枚まで持てるか」（手牌＋山に残っている枚数）。"""
    if visible is None:
        return [None, None, None, None]
    cap = [4 - visible[t] for t in range(N_TILES)]
    return [tuple(cap[0:9]), tuple(cap[9:18]), tuple(cap[18:27]), tuple(cap[27:34])]


def _check(counts: Sequence[int], melds: int) -> None:
    if len(counts) != N_TILES:
        raise ValueError("counts は長さ34のリストにしてください")
    if not 0 <= melds <= 4:
        raise ValueError(f"副露数は0〜4です: {melds}")
    total = sum(counts) + 3 * melds
    if total not in (13, 14):
        raise ValueError(f"手牌の枚数が合いません（手牌 {sum(counts)} 枚、副露 {melds} 組）")


def replacement_regular(counts: Sequence[int], melds: int = 0,
                        visible: Optional[Sequence[int]] = None) -> int:
    """一般形（4面子1雀頭）の置換数。visible を渡すと見えている牌も考える。"""
    caps = _caps(counts, visible)
    m = _suit_distances(tuple(counts[0:9]), False, caps[0])
    p = _suit_distances(tuple(counts[9:18]), False, caps[1])
    s = _suit_distances(tuple(counts[18:27]), False, caps[2])
    z = _suit_distances(tuple(counts[27:34]), True, caps[3])
    left = _merge(m, p)
    right = _merge(s, z)
    need = 4 - melds
    best = _INF
    for k in range(need + 1):
        v = left[k * 2] + right[(need - k) * 2 + 1]
        if v < best:
            best = v
        v = left[k * 2 + 1] + right[(need - k) * 2]
        if v < best:
            best = v
    return best


def replacement_chiitoitsu(counts: Sequence[int], visible: Optional[Sequence[int]] = None) -> int:
    """七対子の置換数。違う種類の対子7つ（同じ牌4枚は対子2つと数えない）。"""
    costs = []
    for t in range(N_TILES):
        c = counts[t]
        if visible is not None and c + (4 - c - visible[t]) < 2:
            continue  # 2枚そろえられない
        costs.append(0 if c >= 2 else 2 - c)
    if len(costs) < 7:
        return _INF
    costs.sort()
    return sum(costs[:7])


def replacement_kokushi(counts: Sequence[int], visible: Optional[Sequence[int]] = None) -> int:
    """国士無双の置換数。么九牌13種を1枚ずつ＋どれか1種をもう1枚。"""
    need = 0
    pair_extra = _INF
    for t in TERMINALS_HONORS:
        c = counts[t]
        limit = 4 if visible is None else 4 - visible[t]
        if limit < 1:
            return _INF
        need += 0 if c >= 1 else 1
        if limit >= 2:
            extra = (0 if c >= 2 else 2 - c) - (0 if c >= 1 else 1)
            if extra < pair_extra:
                pair_extra = extra
    if pair_extra >= _INF:
        return _INF
    return need + pair_extra


def _to_shanten(r: int) -> int:
    return IMPOSSIBLE if r >= _INF else r - 1


def shanten_detail(counts: Sequence[int], melds: int = 0,
                   visible: Optional[Sequence[int]] = None) -> dict:
    """一般形・七対子・国士それぞれの向聴数を返す。副露があると七対子と国士は None。

    visible を渡すと strict（見えている牌を考える）で数えます。visible には手牌を含めないでください。
    """
    _check(counts, melds)
    vis = _visible_ok(counts, visible)
    out = {"regular": _to_shanten(replacement_regular(counts, melds, vis)),
           "chiitoitsu": None, "kokushi": None}
    if melds == 0:
        out["chiitoitsu"] = _to_shanten(replacement_chiitoitsu(counts, vis))
        out["kokushi"] = _to_shanten(replacement_kokushi(counts, vis))
    return out


def shanten(counts: Sequence[int], melds: int = 0, visible: Optional[Sequence[int]] = None,
            forms: str = "all") -> int:
    """向聴数（−1 = 和了形、0 = テンパイ）。

    counts:  長さ34の枚数リスト（13枚 or 14枚。副露した分は含めない）
    melds:   副露（暗槓も含む）の数
    visible: 見えている牌の枚数リスト。渡すと strict で数える（普通は None）
    forms:   "all"（一般形・七対子・国士の小さい方）か "regular"（一般形だけ）
    """
    _check(counts, melds)
    vis = _visible_ok(counts, visible)
    r = replacement_regular(counts, melds, vis)
    if forms == "all" and melds == 0:
        r = min(r, replacement_chiitoitsu(counts, vis), replacement_kokushi(counts, vis))
    elif forms not in ("all", "regular"):
        raise ValueError(f"forms は 'all' か 'regular' です: {forms!r}")
    return _to_shanten(r)


def _visible_ok(counts: Sequence[int], visible: Optional[Sequence[int]]):
    if visible is None:
        return None
    if len(visible) != N_TILES:
        raise ValueError("visible は長さ34のリストにしてください")
    for t in range(N_TILES):
        if visible[t] < 0 or counts[t] + visible[t] > 4:
            raise ValueError(f"手牌と見えている牌の合計が4枚を超えています: 牌番号 {t}")
    return visible


def fast_shanten(counts: list, melds: int, forms_all: bool) -> int:
    """検査を省いた内部用の向聴数（ループの中で何百回も呼ぶため）。strict ではない。"""
    r = replacement_regular(counts, melds, None)
    if forms_all and melds == 0:
        c = replacement_chiitoitsu(counts)
        if c < r:
            r = c
        k = replacement_kokushi(counts)
        if k < r:
            r = k
    return r - 1


def clear_caches() -> None:
    """覚え書きを消す（メモリを空けたいとき用）。"""
    _suit_cache.clear()
    _merge_cache.clear()
