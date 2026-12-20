"""MJAI の牌譜を1局ずつ再生し、打牌の場面ごとに「牌効率から見てどうだったか」を記録する。

標準ライブラリと tileeff（このリポジトリの牌効率の計算機）だけで動きます。riichienv は要りません。

1つの場面 = ある席が手牌（14枚 − 3×副露数）から1枚切った瞬間。立直したあとの打牌（選べないので）は数えません。
立直を宣言する打牌そのものは数えます。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tileeff import Analyzer, best_discards  # noqa: E402
from tileeff.tiles import N_TILES, mjai_to_tile  # noqa: E402

WINDS = {"E": 27, "S": 28, "W": 29, "N": 30}
DRAGONS = (31, 32, 33)


def dora_of(indicator: int) -> int:
    """ドラ表示牌からドラの牌番号を出す。"""
    if indicator < 27:
        base = indicator - indicator % 9
        return base + (indicator % 9 + 1) % 9
    if indicator < 31:
        return 27 + (indicator - 27 + 1) % 4
    return 31 + (indicator - 31 + 1) % 3


def final_ranks(events) -> list[int] | None:
    """1半荘の最終順位（1〜4、席の番号順）。点数が同じなら起家に近い席が上（天鳳と同じ）。"""
    scores = None
    for e in events:
        t = e.get("type")
        if t == "start_kyoku" and e.get("scores"):
            scores = list(e["scores"])
        elif t in ("hora", "ryukyoku") and scores is not None:
            if e.get("scores"):
                scores = list(e["scores"])
            elif e.get("deltas"):
                scores = [s + d for s, d in zip(scores, e["deltas"])]
        elif t == "end_game" and e.get("scores"):
            scores = list(e["scores"])
    if not scores or len(scores) != 4:
        return None
    order = sorted(range(4), key=lambda s: (-scores[s], s))
    ranks = [0] * 4
    for r, s in enumerate(order):
        ranks[s] = r + 1
    return ranks


class Kyoku:
    """1局ぶんの状態（全員の手牌・河・副露・立直）。"""

    def __init__(self, e):
        self.hands = [[0] * N_TILES for _ in range(4)]
        self.hidden = [False] * 4
        for s, tehai in enumerate(e["tehais"]):
            for p in tehai:
                if p == "?":
                    self.hidden[s] = True
                else:
                    self.hands[s][mjai_to_tile(p)] += 1
        self.melds = [0] * 4
        self.open_melds = [False] * 4           # チー・ポン・明槓をしたか（暗槓だけなら門前）
        self.visible = [0] * N_TILES            # 誰から見ても見えている牌（河・副露・ドラ表示牌）
        self.dora = []
        self._add_dora(e.get("dora_marker"))
        self.riichi = [False] * 4               # 立直が成立した（以後の打牌は数えない）
        self.declaring = [False] * 4            # 立直の宣言をして、これから宣言牌を切る
        self.safe = [set() for _ in range(4)]   # 立直者ごとの現物（立直者の河と、立直後に誰かが切った牌）
        self.discards = [0] * 4                 # 自分の打牌の回数（巡目の代わり）
        self.bakaze = WINDS.get(e.get("bakaze", "E"), 27)
        oya = e.get("oya", 0)
        self.jikaze = [27 + (s - oya) % 4 for s in range(4)]

    def _add_dora(self, marker):
        if marker:
            t = mjai_to_tile(marker)
            self.visible[t] += 1
            self.dora.append(dora_of(t))


def decisions(events, depth2=None, game_id=""):
    """1半荘の牌譜から、打牌の場面の記録（dict）を順に返す。

    depth2(seat, kyoku_no, record) が True を返した場面は、2手先の受け入れと良形率も計算します（遅いので一部だけ）。
    """
    k = None
    kyoku_no = -1
    for e in events:
        t = e.get("type")
        if t == "start_kyoku":
            if len(e.get("tehais") or []) != 4:
                return
            k = Kyoku(e)
            kyoku_no += 1
            continue
        if k is None:
            continue
        a = e.get("actor")
        if t == "tsumo":
            if e.get("pai", "?") != "?":
                k.hands[a][mjai_to_tile(e["pai"])] += 1
            else:
                k.hidden[a] = True
        elif t == "dahai":
            tile = mjai_to_tile(e["pai"])
            if not k.riichi[a] and not k.hidden[a]:
                rec = _record(k, a, tile, e, kyoku_no, game_id, depth2)
                if rec is not None:
                    yield rec
            if not k.hidden[a]:
                k.hands[a][tile] -= 1
            k.visible[tile] += 1
            k.discards[a] += 1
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
                k.visible[tt] += 1
            k.melds[a] += 1
            k.open_melds[a] = True
        elif t == "ankan":
            for p in e["consumed"]:
                tt = mjai_to_tile(p)
                k.hands[a][tt] -= 1
                k.visible[tt] += 1
            k.melds[a] += 1
        elif t == "kakan":
            tt = mjai_to_tile(e["pai"])
            k.hands[a][tt] -= 1
            k.visible[tt] += 1
        elif t == "dora":
            k._add_dora(e.get("dora_marker"))
        elif t in ("hora", "ryukyoku", "end_kyoku"):
            k = None if t == "end_kyoku" else k


def _record(k: Kyoku, seat: int, tile: int, e, kyoku_no, game_id, depth2):
    hand = k.hands[seat]
    if sum(hand) + 3 * k.melds[seat] != 14 or min(hand) < 0 or hand[tile] <= 0:
        return None  # 牌譜を読み違えた場面は数えない（数は呼び出し側で集計）
    # 自分から見える牌 = 全員に見えている牌。自分の手牌と合わせて4枚を超えないように丸める
    vis = [min(v, 4 - h) for v, h in zip(k.visible, hand)]
    an = Analyzer(k.melds[seat], vis)
    opts = an.discards(hand, depth=1)
    by_tile = {o.discard: o for o in opts}
    act = by_tile[tile]
    s_min = min(o.shanten for o in opts)
    best = set(best_discards(opts))
    keep = [o for o in opts if o.shanten == s_min]
    u_best = max(o.ukeire.total for o in keep)
    others_riichi = [s for s in range(4) if s != seat and (k.riichi[s] or k.declaring[s])]
    safe_vs = [k.safe[s] for s in others_riichi if k.riichi[s]]
    yakuhai = set(DRAGONS) | {k.bakaze, k.jikaze[seat]}
    rec = {
        "g": game_id, "seat": seat, "ky": kyoku_no, "turn": k.discards[seat] + 1,
        "melds": k.melds[seat], "open": k.open_melds[seat],
        "riichi_decl": k.declaring[seat], "tsumogiri": bool(e.get("tsumogiri")),
        "others_riichi": len(others_riichi),
        "n_opts": len(opts), "n_best": len(best), "n_keep": len(keep),
        "sh_before": s_min,                      # 一番良く切ったときの向聴数（= 14枚の手の向聴数）
        "sh_after": act.shanten,
        "uk": act.ukeire.total, "uk_best": u_best,
        "is_best": tile in best,
        "keeps": act.shanten == s_min,
        "tile": tile,
        "dora_cut": tile in k.dora or (e["pai"].endswith("r")),
        "best_has_dora": any(b in k.dora for b in best),
        "yakuhai_pair_cut": tile in yakuhai and hand[tile] >= 2,
        "best_yakuhai_pair": any(b in yakuhai and hand[b] >= 2 for b in best),
        "honor": tile >= 27,
    }
    if safe_vs:
        rec["safe"] = all(tile in sv for sv in safe_vs)
        rec["best_safe"] = any(all(b in sv for sv in safe_vs) for b in best)
        rec["any_safe"] = any(all(o.discard in sv for sv in safe_vs) for o in opts)
    if depth2 is not None and s_min >= 1 and depth2(seat, kyoku_no, rec):
        opts2 = an.discards(hand, depth=2)
        by2 = {o.discard: o for o in opts2}
        best2 = set(best_discards(opts2, key="next"))
        keep2 = [o for o in opts2 if o.shanten == s_min]
        rec["d2"] = True
        rec["is_best2"] = tile in best2
        nu = [o.next_ukeire or 0.0 for o in keep2]
        rec["nu"] = by2[tile].next_ukeire
        rec["nu_best"] = max(nu)
        # 2手先の受け入れだけで見た最善（1手先の受け入れは問わない、向聴数は保つ）
        rec["is_best_nu"] = act.shanten == s_min and abs((by2[tile].next_ukeire or 0.0) - max(nu)) < 1e-9
        if s_min == 1:
            gs = [o.good_shape_rate for o in keep2 if o.good_shape_rate is not None]
            rec["gs"] = by2[tile].good_shape_rate
            rec["gs_best"] = max(gs) if gs else None
            # 受け入れ最大の打牌の中で一番良い良形率
            gsb = [by2[b].good_shape_rate for b in best if by2[b].good_shape_rate is not None]
            rec["gs_of_best"] = max(gsb) if gsb else None
    return rec
