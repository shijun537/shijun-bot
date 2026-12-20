"""tileeff: 牌効率（向聴数・受け入れ枚数・2手先の受け入れ）の計算。

    from tileeff import parse_hand, shanten, ukeire, analyze

    hand = parse_hand("123m456p789s2355z")   # 14枚
    for opt in analyze(hand, depth=2)[:3]:
        print(opt.to_dict())

牌の番号・手牌の持ち方は tiles.py、定義は README.md を見てください。
"""
from .efficiency import Analyzer, DiscardOption, Ukeire, analyze, best_discards, ukeire
from .shanten import IMPOSSIBLE, clear_caches, shanten, shanten_detail
from .simulate import SpeedEstimate, estimate_speed
from .tiles import (counts_from_mjai, counts_to_str, mjai_to_tile, parse_hand, parse_tiles,
                    tile_name, tile_name_ja, tile_to_mjai, to_counts)

__all__ = [
    "Analyzer", "DiscardOption", "Ukeire", "analyze", "best_discards", "ukeire",
    "IMPOSSIBLE", "clear_caches", "shanten", "shanten_detail",
    "SpeedEstimate", "estimate_speed",
    "counts_from_mjai", "counts_to_str", "mjai_to_tile", "parse_hand", "parse_tiles",
    "tile_name", "tile_name_ja", "tile_to_mjai", "to_counts",
]
