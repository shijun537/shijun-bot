"""受け入れ枚数と、打牌ごとの牌効率。

用語:
  有効牌（受け入れ）: 引くと向聴数が1つ下がる牌
  受け入れ枚数:       有効牌が、見えていない分で何枚残っているか（4 − 手牌 − 見えている牌）
  2手先の受け入れ:     有効牌を引いて、いちばん受け入れが広くなる打牌をしたときの受け入れ枚数を、
                       引く牌の残り枚数で重みをつけて平均したもの
  良形率:             1向聴のとき、有効牌を引いてテンパイしたら「良い待ち」になる割合
                       良い待ち = 待ち牌の理論枚数（4 × 種類 − 自分の手牌にある分）が5枚以上。
                       両面（8枚）・延べ単（6枚）などが入り、嵌張・辺張・双碰・単騎（4枚以下）は入らない
  k枚以内の和了確率:   この打牌のあと、自分のツモだけで k 枚以内に和了形になる確率（Li & Yan 2019 の
                       step-k value）。ツモのたびに一番確率が高くなる牌を切るとして計算します。
                       k = (14枚の手の向聴数 + 1) + extra。extra=0 なら最短で和了する確率、
                       extra=1 なら1枚ぶんの寄り道（待ちの付け替えや形の組み替え）も数えます。
                       見えていない牌（4 − 手牌 − 見えている牌 − この打牌）から戻さずに引くとし、
                       先読みの中で切った牌は見えている牌に足しません（計算を使い回すため）。
                       ロン・鳴き・役の有無・他家の和了は考えません（一人麻雀）。

打牌した牌は自分の河に出るので、打牌後の受け入れでは「見えている牌」に数えます。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from .shanten import _check, _visible_ok, fast_shanten
from .tiles import N_TILES, tile_name

GOOD_WAIT_MIN = 5


@dataclass
class Ukeire:
    """13枚（副露込みで13枚相当）の手の受け入れ。"""
    shanten: int
    tiles: dict = field(default_factory=dict)   # 牌番号 -> 残り枚数（0枚の有効牌も入る）
    total: int = 0                               # 残り枚数の合計
    kinds: int = 0                               # 有効牌の種類数

    def names(self) -> list[str]:
        return [tile_name(t) for t in sorted(self.tiles)]


@dataclass
class DiscardOption:
    """14枚の手から1枚切ったときの評価。"""
    discard: int                  # 切る牌の番号
    shanten: int                  # 切った後の向聴数
    ukeire: Ukeire                # 切った後の受け入れ
    next_ukeire: Optional[float] = None    # 2手先の受け入れ（depth=2 のとき）
    good_shape_rate: Optional[float] = None  # 良形率（切った後が1向聴のとき）
    wait_theoretical: Optional[int] = None   # テンパイなら待ちの理論枚数
    win_prob: Optional[float] = None         # k枚以内の和了確率（win_extra を指定したとき）

    @property
    def name(self) -> str:
        return tile_name(self.discard)

    def to_dict(self) -> dict:
        return {
            "discard": self.name,
            "shanten": self.shanten,
            "ukeire_total": self.ukeire.total,
            "ukeire_kinds": self.ukeire.kinds,
            "ukeire_tiles": {tile_name(t): n for t, n in sorted(self.ukeire.tiles.items())},
            "next_ukeire": None if self.next_ukeire is None else round(self.next_ukeire, 3),
            "good_shape_rate": None if self.good_shape_rate is None else round(self.good_shape_rate, 4),
            "wait_theoretical": self.wait_theoretical,
            "win_prob": None if self.win_prob is None else round(self.win_prob, 6),
        }


class Analyzer:
    """1つの局面（副露数と見えている牌が決まっている）で、手を何通りも調べるための入れ物。

    同じ手の受け入れを何度も数えないよう、結果を覚えておきます。
    """

    def __init__(self, melds: int = 0, visible: Optional[Sequence[int]] = None, forms: str = "all"):
        if forms not in ("all", "regular"):
            raise ValueError(f"forms は 'all' か 'regular' です: {forms!r}")
        self.melds = melds
        self.visible = list(visible) if visible is not None else [0] * N_TILES
        self.forms_all = forms == "all"
        self._uk_cache: dict = {}
        self._win_cache: dict = {}

    # -- 基本 -------------------------------------------------------------
    def shanten(self, counts: list) -> int:
        return fast_shanten(counts, self.melds, self.forms_all)

    def ukeire(self, counts: list, extra_visible: Optional[dict] = None,
               base_shanten: Optional[int] = None) -> Ukeire:
        """13枚の手の受け入れ。extra_visible は {牌番号: 枚数} で、さらに見えている牌（切った牌など）。"""
        key = (tuple(counts), tuple(sorted(extra_visible.items())) if extra_visible else ())
        hit = self._uk_cache.get(key)
        if hit is not None:
            return hit
        s0 = self.shanten(counts) if base_shanten is None else base_shanten
        res = Ukeire(shanten=s0)
        if s0 >= 0:
            vis = self.visible
            for t in range(N_TILES):
                if counts[t] >= 4:
                    continue
                counts[t] += 1
                s1 = self.shanten(counts)
                counts[t] -= 1
                if s1 < s0:
                    left = 4 - counts[t] - vis[t]
                    if extra_visible:
                        left -= extra_visible.get(t, 0)
                    left = max(left, 0)
                    res.tiles[t] = left
                    res.total += left
            res.kinds = len(res.tiles)
        self._uk_cache[key] = res
        return res

    def wait_theoretical(self, counts: list, uk: Ukeire) -> int:
        """テンパイの手の、待ち牌の理論枚数（見えている牌は引かず、自分の手牌の分だけ引く）。"""
        return sum(4 - counts[t] for t in uk.tiles)

    # -- 14枚の手 ---------------------------------------------------------
    def discards(self, counts: Sequence[int], depth: int = 1,
                 win_extra: Optional[int] = None) -> list[DiscardOption]:
        """14枚の手について、切れる牌ごとの評価を返す（向聴数が小さい順→受け入れが多い順）。

        depth=2 にすると、2手先の受け入れと良形率も出す（その分遅くなる）。
        win_extra を指定すると、k枚以内の和了確率（k = 向聴数 + 1 + win_extra）も出す。
        並べる順は win_extra があっても変えません（受け入れ最大の物差しはそのまま）。
        """
        hand = list(counts)
        out: list[DiscardOption] = []
        for d in range(N_TILES):
            if hand[d] == 0:
                continue
            hand[d] -= 1
            s = self.shanten(hand)
            uk = self.ukeire(hand, {d: 1}, base_shanten=s)
            opt = DiscardOption(discard=d, shanten=s, ukeire=uk)
            if s == 0:
                opt.wait_theoretical = self.wait_theoretical(hand, uk)
            if depth >= 2 and s >= 1:
                opt.next_ukeire, opt.good_shape_rate = self._second_step(hand, uk, {d: 1})
            hand[d] += 1
            out.append(opt)
        if win_extra is not None:
            probs = self.win_probs(hand, win_extra)
            for o in out:
                o.win_prob = probs[o.discard]
        out.sort(key=_sort_key)
        return out

    # -- k枚以内の和了確率（Li & Yan 2019 の step-k value） -------------------
    def win_horizon(self, counts14: Sequence[int], extra: int) -> int:
        """14枚の手で使う k（向聴数 + 1 + extra）。"""
        if extra < 0:
            raise ValueError(f"extra は0以上です: {extra}")
        hand = list(counts14)
        return self.shanten(hand) + 1 + extra

    def win_probs(self, counts14: Sequence[int], extra: int = 1) -> dict:
        """14枚の手の打牌ごとに、k枚以内のツモで和了形になる確率 {牌番号: 確率} を返す。"""
        hand = list(counts14)
        k = self.win_horizon(hand, extra)
        out = {}
        for d in range(N_TILES):
            if hand[d] == 0:
                continue
            hand[d] -= 1
            out[d] = self._win13(hand, k, d)
            hand[d] += 1
        return out

    def _left(self, counts: list, t: int, root: int) -> int:
        return max(0, 4 - counts[t] - self.visible[t] - (t == root))

    def _win13(self, hand13: list, r: int, root: int) -> float:
        """13枚の手から、あと r 枚以内のツモで和了する確率（最善の打牌を続けるとき）。"""
        key = (tuple(hand13), r, root)
        hit = self._win_cache.get(key)
        if hit is not None:
            return hit
        s = self.shanten(hand13)
        if s < 0 or s + 1 > r:
            self._win_cache[key] = 0.0
            return 0.0
        n = sum(self._left(hand13, t, root) for t in range(N_TILES))
        if n == 0:
            self._win_cache[key] = 0.0
            return 0.0
        total = 0.0
        tight = s + 1 == r   # 寄り道の余裕がないときは、向聴数が下がる牌だけ見ればよい
        for t in range(N_TILES):
            if hand13[t] >= 4:
                continue
            left = self._left(hand13, t, root)
            if left == 0:
                continue
            hand13[t] += 1
            s1 = self.shanten(hand13)
            if not tight or s1 < s:
                total += left * self._win14(hand13, s1, r - 1, root)
            hand13[t] -= 1
        p = total / n
        self._win_cache[key] = p
        return p

    def _win14(self, hand14: list, s14: int, r: int, root: int) -> float:
        """ツモった後の14枚の手。和了形なら1、そうでなければ一番良い打牌をしたときの確率。"""
        if s14 < 0:
            return 1.0
        if r == 0 or s14 + 1 > r:
            return 0.0
        best = 0.0
        for d in range(N_TILES):
            if hand14[d] == 0:
                continue
            hand14[d] -= 1
            p = self._win13(hand14, r, root)
            hand14[d] += 1
            if p > best:
                best = p
        return best

    def _second_step(self, hand13: list, uk: Ukeire, extra: dict):
        """有効牌を引いた後の、いちばん良い打牌での受け入れの平均と、良形率（1向聴のとき）。"""
        s = uk.shanten
        weight = 0
        total = 0.0
        good = 0.0
        for t, left in uk.tiles.items():
            if left <= 0:
                continue
            hand13[t] += 1
            best_uk = -1
            best_theory = -1
            for d2 in range(N_TILES):
                if hand13[d2] == 0:
                    continue
                hand13[d2] -= 1
                if self.shanten(hand13) == s - 1:
                    ex = dict(extra)
                    ex[d2] = ex.get(d2, 0) + 1
                    uk2 = self.ukeire(hand13, ex, base_shanten=s - 1)
                    theory = self.wait_theoretical(hand13, uk2) if s - 1 == 0 else 0
                    if (uk2.total, theory) > (best_uk, best_theory):
                        best_uk, best_theory = uk2.total, theory
                hand13[d2] += 1
            hand13[t] -= 1
            if best_uk < 0:
                continue
            weight += left
            total += left * best_uk
            if s == 1 and best_theory >= GOOD_WAIT_MIN:
                good += left
        if weight == 0:
            return 0.0, (0.0 if s == 1 else None)
        return total / weight, (good / weight if s == 1 else None)


def _sort_key(o: DiscardOption):
    return (o.shanten, -o.ukeire.total,
            -(o.next_ukeire or 0.0), -(o.good_shape_rate or 0.0), o.discard)


# ---------------------------------------------------------------------------
# 使いやすい入口
# ---------------------------------------------------------------------------


def ukeire(counts: Sequence[int], melds: int = 0, visible: Optional[Sequence[int]] = None,
           forms: str = "all") -> Ukeire:
    """13枚（副露込み）の手の受け入れ。visible は見えている牌（手牌は含めない）。"""
    _check(counts, melds)
    if sum(counts) + 3 * melds != 13:
        raise ValueError("ukeire() は13枚の手に使います。14枚なら analyze() を使ってください")
    _visible_ok(counts, visible)
    return Analyzer(melds, visible, forms).ukeire(list(counts))


def analyze(counts: Sequence[int], melds: int = 0, visible: Optional[Sequence[int]] = None,
            depth: int = 1, forms: str = "all", win_extra: Optional[int] = None) -> list[DiscardOption]:
    """14枚（副露込み）の手について、打牌ごとの向聴数・受け入れ（depth=2 なら2手先と良形率も）。

    win_extra を指定すると、k枚以内の和了確率（k = 向聴数 + 1 + win_extra）も出す。
    """
    _check(counts, melds)
    if sum(counts) + 3 * melds != 14:
        raise ValueError("analyze() は14枚の手に使います。13枚なら ukeire() を使ってください")
    _visible_ok(counts, visible)
    return Analyzer(melds, visible, forms).discards(counts, depth=depth, win_extra=win_extra)


def best_discards(options: list[DiscardOption], key: str = "ukeire") -> list[int]:
    """いちばん良い打牌（同点なら全部）の牌番号を返す。

    key="ukeire": 向聴数が最小で、受け入れ枚数が最大のもの
    key="next":   さらに2手先の受け入れも最大のもの（depth=2 の結果に使う）
    key="win":    k枚以内の和了確率が最大のもの（win_extra を指定した結果に使う。向聴数は問わない）
    """
    if not options:
        return []
    if key == "win":
        if any(o.win_prob is None for o in options):
            raise ValueError("key='win' には win_extra を指定した結果を渡してください")
        w = max(o.win_prob for o in options)
        return sorted(o.discard for o in options if abs(o.win_prob - w) < 1e-12)
    s = min(o.shanten for o in options)
    cand = [o for o in options if o.shanten == s]
    u = max(o.ukeire.total for o in cand)
    cand = [o for o in cand if o.ukeire.total == u]
    if key == "next":
        n = max((o.next_ukeire or 0.0) for o in cand)
        cand = [o for o in cand if abs((o.next_ukeire or 0.0) - n) < 1e-9]
    elif key != "ukeire":
        raise ValueError(f"key は 'ukeire' か 'next' です: {key!r}")
    return sorted(o.discard for o in cand)
