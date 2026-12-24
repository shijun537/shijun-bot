"""段1: 自分で書いた向聴数の計算が riichienv の calculate_shanten と一致するかを確かめる（PC。riichienv が要る）。

ランダムな手（13枚と14枚、副露なし）で「min(通常の手, 七対子, 国士) = calculate_shanten」を確かめる。
七対子・対子の多い手が少ないと確かめにならないので、半分は対子を多く含む手から作る。

  python research/chiitoitsu/check_shanten.py --n 10000
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.routes import all_shanten, regular_shanten, chiitoi_shanten  # noqa: E402


def random_hand(rnd, size, pairy):
    wall = [t for t in range(136)]
    if not pairy:
        return rnd.sample(wall, size)
    kinds = rnd.sample(range(34), 7)
    tiles = []
    for k in kinds[:rnd.randint(3, 7)]:
        tiles += [k * 4, k * 4 + 1]
    rest = [t for t in wall if t not in tiles]
    tiles += rnd.sample(rest, size - len(tiles)) if len(tiles) < size else []
    return tiles[:size]


def main(argv=None):
    from riichienv import calculate_shanten
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rnd = random.Random(args.seed)
    bad, diff_forms = [], 0
    for i in range(args.n):
        size = 13 if i % 2 else 14
        tiles = random_hand(rnd, size, pairy=i % 4 >= 2)
        c = [0] * 34
        for t in tiles:
            c[t // 4] += 1
        mine, theirs = all_shanten(c), int(calculate_shanten(list(tiles)))
        if regular_shanten(c) != chiitoi_shanten(c):
            diff_forms += 1
        if mine != theirs:
            bad.append((sorted(tiles), mine, theirs))
    print(f"{args.n} 個の手で、一致しなかったのは {len(bad)} 個（通常の手と七対子の向聴数が違う手は {diff_forms} 個）")
    for b in bad[:10]:
        print("  ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
