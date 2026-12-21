"""コマンドラインで何切るを調べる。

  python -m tileeff 239m459p123678s11z
  python -m tileeff 239m459p123678s11z --depth 2 --visible 1m4m
  python -m tileeff 123m456p78s11z --melds 1          # 13枚相当なら受け入れだけ出す
  python -m tileeff 24m3577p234678s11z --speed        # 一人麻雀での速さの見積もりも出す（遅い）
"""
from __future__ import annotations

import argparse

from . import analyze, estimate_speed, parse_hand, shanten_detail, tile_name, ukeire
from .tiles import parse_tiles, to_counts


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m tileeff", description="牌効率（向聴数と受け入れ）を出します")
    ap.add_argument("hand", help='手牌。例: "239m459p123678s11z"（副露した牌は含めない）')
    ap.add_argument("--melds", type=int, default=0, help="副露（暗槓を含む）の数")
    ap.add_argument("--visible", default="", help='見えている牌（河・ドラ表示牌・他家の副露）。例: "1m4m5z"')
    ap.add_argument("--depth", type=int, default=1, choices=(1, 2), help="2 で2手先の受け入れと良形率も出す")
    ap.add_argument("--speed", action="store_true", help="一人麻雀でのテンパイ・和了の確率も見積もる（遅い）")
    ap.add_argument("--draws", type=int, default=12, help="--speed で何回ツモるか")
    ap.add_argument("--top", type=int, default=8, help="上位何個の打牌を出すか")
    args = ap.parse_args(argv)

    counts = parse_hand(args.hand)
    visible = to_counts(parse_tiles(args.visible)) if args.visible else None
    total = sum(counts) + 3 * args.melds
    detail = shanten_detail(counts, args.melds)
    print(f"向聴数: 一般形 {detail['regular']} / 七対子 {detail['chiitoitsu']} / 国士 {detail['kokushi']}")

    if total == 13:
        uk = ukeire(counts, args.melds, visible)
        print(f"受け入れ: {uk.kinds}種 {uk.total}枚  " + " ".join(f"{tile_name(t)}:{n}" for t, n in sorted(uk.tiles.items())))
        if args.speed:
            est = estimate_speed(counts, args.melds, visible, draws=args.draws)
            print(f"{args.draws}巡以内: テンパイ {est.tenpai_rate:.0%} / ツモ和了 {est.win_rate:.0%}")
        return

    opts = analyze(counts, args.melds, visible, depth=args.depth)
    header = "打牌  向聴  受け入れ"
    if args.depth == 2:
        header += "  2手先  良形率"
    if args.speed:
        header += f"  {args.draws}巡テンパイ"
    print(header)
    for o in opts[:args.top]:
        line = f"{o.name:>4}  {o.shanten:>4}  {o.ukeire.kinds:>2}種{o.ukeire.total:>3}枚"
        if args.depth == 2:
            nu = "-" if o.next_ukeire is None else f"{o.next_ukeire:.1f}"
            gs = "-" if o.good_shape_rate is None else f"{o.good_shape_rate:.0%}"
            line += f"  {nu:>5}  {gs:>5}"
        if args.speed:
            hand13 = list(counts)
            hand13[o.discard] -= 1
            vis = list(visible) if visible else [0] * 34
            vis[o.discard] += 1
            est = estimate_speed(hand13, args.melds, vis, draws=args.draws, trials=100)
            line += f"  {est.tenpai_rate:>8.0%}"
        line += "  " + " ".join(tile_name(t) for t in sorted(o.ukeire.tiles))
        print(line)


if __name__ == "__main__":
    main()
