"""牌の表し方。

牌は 0〜33 の番号で表します。
  0〜8   萬子 1m〜9m
  9〜17  筒子 1p〜9p
  18〜26 索子 1s〜9s
  27〜33 字牌 東南西北白發中（1z〜7z）

手牌は「各番号の牌が何枚あるか」の長さ34のリスト（counts）で持ちます。
赤ドラ（0m / 5mr など）は普通の5として数えます。牌効率には関係しないためです。
"""
from __future__ import annotations

from typing import Iterable, Sequence

N_TILES = 34
SUITS = "mpsz"
HONOR_NAMES = "東南西北白發中"

# 么九牌（国士無双の13種）
TERMINALS_HONORS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)

# MJAI 形式（RiichiLab の牌譜とサーバー）の字牌の書き方
_MJAI_HONORS = {"E": 27, "S": 28, "W": 29, "N": 30, "P": 31, "F": 32, "C": 33}
_MJAI_NAMES = {v: k for k, v in _MJAI_HONORS.items()}


def tile_name(t: int) -> str:
    """番号を "1m" や "7z" の形にする。"""
    if not 0 <= t < N_TILES:
        raise ValueError(f"牌の番号が範囲外です: {t}")
    return f"{t % 9 + 1}{SUITS[t // 9]}"


def tile_name_ja(t: int) -> str:
    """番号を "1萬" や "東" の形にする（アプリの表示用）。"""
    if t >= 27:
        return HONOR_NAMES[t - 27]
    return f"{t % 9 + 1}{'萬筒索'[t // 9]}"


def parse_tiles(text: str) -> list[int]:
    """"123m456p789s11z" のような書き方を、牌の番号のリストにする。

    0 は赤5として5に読みます。空白は無視します。
    """
    tiles: list[int] = []
    digits: list[int] = []
    for ch in text.replace(" ", ""):
        if ch.isdigit():
            digits.append(int(ch))
        elif ch in SUITS:
            if not digits:
                raise ValueError(f"数字の無い '{ch}' があります: {text!r}")
            base = SUITS.index(ch) * 9
            for d in digits:
                n = 5 if d == 0 else d
                if ch == "z" and not 1 <= n <= 7:
                    raise ValueError(f"字牌は 1z〜7z です: {d}{ch}")
                tiles.append(base + n - 1)
            digits = []
        else:
            raise ValueError(f"読めない文字があります: {ch!r} in {text!r}")
    if digits:
        raise ValueError(f"最後の数字に m/p/s/z が付いていません: {text!r}")
    return tiles


def to_counts(tiles: Iterable[int]) -> list[int]:
    """牌の番号のリストを、長さ34の枚数リストにする。"""
    counts = [0] * N_TILES
    for t in tiles:
        counts[t] += 1
        if counts[t] > 4:
            raise ValueError(f"{tile_name(t)} が5枚以上あります")
    return counts


def parse_hand(text: str) -> list[int]:
    """"123m456p789s11z" を長さ34の枚数リストにする。"""
    return to_counts(parse_tiles(text))


def counts_to_str(counts: Sequence[int]) -> str:
    """枚数リストを "123m456p11z" の形に戻す。"""
    out = []
    for s in range(4):
        digits = "".join(str(i + 1) * counts[s * 9 + i] for i in range(9 if s < 3 else 7))
        if digits:
            out.append(digits + SUITS[s])
    return "".join(out)


def mjai_to_tile(pai: str) -> int:
    """MJAI の牌の書き方（"5mr", "E", "P" など）を番号にする。"""
    if pai in _MJAI_HONORS:
        return _MJAI_HONORS[pai]
    if len(pai) >= 2 and pai[0].isdigit() and pai[1] in "mps":
        n = int(pai[0])
        if 1 <= n <= 9:
            return SUITS.index(pai[1]) * 9 + n - 1
    raise ValueError(f"MJAI の牌として読めません: {pai!r}")


def tile_to_mjai(t: int) -> str:
    """番号を MJAI の書き方にする（赤は付けません）。"""
    if t >= 27:
        return _MJAI_NAMES[t]
    return tile_name(t)


def counts_from_mjai(pais: Iterable[str]) -> list[int]:
    """MJAI の牌のリストを枚数リストにする。"?"（見えない牌）は飛ばします。"""
    return to_counts(mjai_to_tile(p) for p in pais if p != "?")
