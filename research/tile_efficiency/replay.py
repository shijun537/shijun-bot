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
from tileeff.tiles import N_TILES, counts_to_str, mjai_to_tile, tile_name  # noqa: E402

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
        self.reds = [[0] * N_TILES for _ in range(4)]   # 手牌にある赤5の枚数（5の位置だけ使う）
        self.meld_tiles = [[] for _ in range(4)]         # 副露・暗槓した牌
        self.meld_reds = [0] * 4                         # 副露・暗槓に入った赤5の枚数
        self.river = [set() for _ in range(4)]           # 自分の河（フリテンの判定用）
        self.hidden = [False] * 4
        for s, tehai in enumerate(e["tehais"]):
            for p in tehai:
                if p == "?":
                    self.hidden[s] = True
                else:
                    self.hands[s][mjai_to_tile(p)] += 1
                    if p.endswith("r"):
                        self.reds[s][mjai_to_tile(p)] += 1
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
        self.oya = oya
        self.jikaze = [27 + (s - oya) % 4 for s in range(4)]
        # 局の始めの順位（点数が同じなら席の番号が小さい方が上。final_ranks と同じ決め方）
        sc = e.get("scores")
        self.place = None
        if isinstance(sc, list) and len(sc) == 4:
            order = sorted(range(4), key=lambda x: (-sc[x], x))
            self.place = [order.index(x) + 1 for x in range(4)]
            # ラスとの点差: 1〜3位はラスより何点上か、ラスは3位より何点下か（負の数）
            last, third = order[3], order[2]
            self.gap_last = [sc[x] - (sc[third] if x == last else sc[last]) for x in range(4)]
        self.round = f"{e.get('bakaze', 'E')}{e.get('kyoku', 1)}"

    def _add_dora(self, marker):
        if marker:
            t = mjai_to_tile(marker)
            self.visible[t] += 1
            self.dora.append(dora_of(t))


def decisions(events, depth2=None, game_id="", light=False, win=None):
    """1半荘の牌譜から、打牌の場面の記録（dict）を順に返す。

    depth2(seat, kyoku_no, record) が True を返した場面は、2手先の受け入れと良形率も計算します（遅いので一部だけ）。
    light=True なら、他家が立直している場面と、手に孤立した字牌（1枚だけの字牌）がある場面だけを返します
    （押し引きと孤立した役牌だけを多くの対局で数えるため。返す場面の中身は light=False のときと同じ）。
    win(seat, kyoku_no, record) が整数 extra を返した場面は、k枚以内の和了確率
    （k = 向聴数 + 1 + extra、Li & Yan 2019 の step-k value）も計算します。None なら計算しません。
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
                if e["pai"].endswith("r"):
                    k.reds[a][mjai_to_tile(e["pai"])] += 1
            else:
                k.hidden[a] = True
        elif t == "dahai":
            tile = mjai_to_tile(e["pai"])
            if not k.riichi[a] and not k.hidden[a]:
                rec = _record(k, a, tile, e, kyoku_no, game_id, depth2, light, win)
                if rec is not None:
                    yield rec
            if not k.hidden[a]:
                k.hands[a][tile] -= 1
                if e["pai"].endswith("r"):
                    k.reds[a][tile] -= 1
            k.river[a].add(tile)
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
                k.reds[a][tt] -= p.endswith("r")
                k.meld_reds[a] += p.endswith("r")
                k.visible[tt] += 1
                k.meld_tiles[a].append(tt)
            k.meld_tiles[a].append(mjai_to_tile(e["pai"]))
            k.meld_reds[a] += e["pai"].endswith("r")
            k.melds[a] += 1
            k.open_melds[a] = True
        elif t == "ankan":
            for p in e["consumed"]:
                tt = mjai_to_tile(p)
                k.hands[a][tt] -= 1
                k.reds[a][tt] -= p.endswith("r")
                k.meld_reds[a] += p.endswith("r")
                k.visible[tt] += 1
                k.meld_tiles[a].append(tt)
            k.melds[a] += 1
        elif t == "kakan":
            tt = mjai_to_tile(e["pai"])
            k.hands[a][tt] -= 1
            k.reds[a][tt] -= e["pai"].endswith("r")
            k.meld_reds[a] += e["pai"].endswith("r")
            k.visible[tt] += 1
            k.meld_tiles[a].append(tt)
        elif t == "dora":
            k._add_dora(e.get("dora_marker"))
        elif t in ("hora", "ryukyoku", "end_kyoku"):
            k = None if t == "end_kyoku" else k


def _record(k: Kyoku, seat: int, tile: int, e, kyoku_no, game_id, depth2, light=False, win=None):
    hand = k.hands[seat]
    if sum(hand) + 3 * k.melds[seat] != 14 or min(hand) < 0 or hand[tile] <= 0:
        return None  # 牌譜を読み違えた場面は数えない（数は呼び出し側で集計）
    if light and not any(k.riichi[s] or k.declaring[s] for s in range(4) if s != seat) \
            and not any(hand[t] == 1 for t in range(27, 34)):
        return None  # 軽い実行: 押し引きにも孤立した字牌にも関係しない場面は計算しない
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
        # 孤立した字牌（手に1枚だけ）: 受け入れ最大の牌に含まれるか、実際に切ったか
        "iso_yakuhai_best": any(b >= 27 and b in yakuhai and hand[b] == 1 for b in best),
        "iso_guest_best": any(b >= 27 and b not in yakuhai and hand[b] == 1 for b in best),
        "cut_iso_yakuhai": tile >= 27 and tile in yakuhai and hand[tile] == 1,
        "cut_iso_guest": tile >= 27 and tile not in yakuhai and hand[tile] == 1,
    }
    if rec["iso_yakuhai_best"]:
        # 受け入れ最大に入っている孤立した役牌のうち、一番見えていない牌が場に何枚見えているか
        rec["iso_yakuhai_seen"] = min(vis[b] for b in best if b >= 27 and b in yakuhai and hand[b] == 1)
    if k.place:
        rec["place"] = k.place[seat]
        rec["gap_last"] = k.gap_last[seat]
    rec["round"] = k.round
    if not others_riichi:
        _hidden_tenpai(k, seat, tile, best, rec)
    if others_riichi:
        # 手の打点の目安: 手牌と副露にあるドラ・赤5の枚数（打牌の前、14枚で数える）
        rec["n_dora"] = (sum(hand[d] for d in k.dora) + sum(k.meld_tiles[seat].count(d) for d in k.dora)
                         + sum(k.reds[seat]) + k.meld_reds[seat])
        # 相手の打点の目安: 立直（宣言中を含む）した他家に親がいるか（Mizukami & Tsuruoka 2015 の相手モデルを参考に）
        rec["riichi_dealer"] = k.oya in others_riichi
    if safe_vs:
        rec["safe"] = all(tile in sv for sv in safe_vs)
        rec["best_safe"] = any(all(b in sv for sv in safe_vs) for b in best)
        rec["any_safe"] = any(all(o.discard in sv for sv in safe_vs) for o in opts)
    if not rec["is_best"]:
        _value_reasons(k, seat, tile, e, hand, best, rec)
        if s_min == 0 and act.shanten == 0:
            # 待ちの質: 受け入れ最大の待ちがどれもフリテンで、実際の待ちはフリテンでない
            riv = k.river[seat] | {tile}
            rec["furiten_avoid"] = (all(any(w in (k.river[seat] | {b}) for w in by_tile[b].ukeire.tiles) for b in best)
                                    and not any(w in riv for w in act.ukeire.tiles))
        if s_min == 0 and act.shanten == 0:
            # 么九牌の待ち: 実際の待ちは全部么九牌（1・9・字牌）で、受け入れ最大の待ちはそうでない
            yao = set((0, 8, 9, 17, 18, 26) + tuple(range(27, 34)))
            rec["yaochu_wait"] = (bool(act.ukeire.tiles) and all(w in yao for w in act.ukeire.tiles)
                                  and not all(all(w in yao for w in by_tile[b].ukeire.tiles) for b in best))
        # 孤立した字牌を残した: 受け入れ最大の牌がどれも手に1枚だけの字牌で、実際は数牌を切った
        if tile < 27 and all(b >= 27 and hand[b] == 1 for b in best):
            rec["keep_honor"] = ("役牌" if all(b in yakuhai for b in best)
                                 else "客風" if not any(b in yakuhai for b in best) else "両方")
            rec["keep_honor_seen"] = min(vis[b] for b in best)  # 0 = まだ1枚も見えていない（生牌）
        rec["hand"] = counts_to_str(hand) + (f" +{k.melds[seat]}副露" if k.melds[seat] else "")
        rec["act_name"] = tile_name(tile)
        rec["best_names"] = [tile_name(b) for b in sorted(best)]
        rec["dora_names"] = [tile_name(d) for d in sorted(set(k.dora))]
        if safe_vs:
            rec["safe_names"] = [tile_name(t) for t in range(34) if hand[t] and all(t in sv for sv in safe_vs)]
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
        # 受け入れ最大の牌より、2手先の受け入れが多い牌を切ったか
        nub = max((by2[b].next_ukeire or 0.0) for b in best)
        rec["nu_over_best"] = act.shanten == s_min and (by2[tile].next_ukeire or 0.0) > nub + 1e-9
        if s_min == 1:
            gs = [o.good_shape_rate for o in keep2 if o.good_shape_rate is not None]
            rec["gs"] = by2[tile].good_shape_rate
            rec["gs_best"] = max(gs) if gs else None
            # 受け入れ最大の打牌の中で一番良い良形率
            gsb = [by2[b].good_shape_rate for b in best if by2[b].good_shape_rate is not None]
            rec["gs_of_best"] = max(gsb) if gsb else None
    extra = win(seat, kyoku_no, rec) if win is not None else None
    if extra is not None:
        _win_fields(an, hand, tile, best, extra, rec)
    return rec


def _win_fields(an, hand, tile, best, extra, rec):
    """もう1つの物差し: k枚以内の和了確率が最大の牌を切ったか（受け入れ最大の物差しとは別に記録する）。"""
    probs = an.win_probs(hand, extra)
    w = max(probs.values())
    best_w = {d for d, p in probs.items() if abs(p - w) < 1e-12}
    rec["wk"] = an.win_horizon(hand, extra)
    rec["wp"] = probs[tile]
    rec["wp_best"] = w
    rec["is_best_win"] = w > 0 and tile in best_w
    rec["win_agree"] = bool(best_w & best)          # 受け入れ最大の牌と、和了確率最大の牌が重なるか
    rec["wp_of_ukbest"] = max(probs[b] for b in best)  # 受け入れ最大の牌を切ったときの和了確率（同点なら一番良いもの）
    # 人が数えられる形の候補（受け入れ最大から RULE_WINDOW 枚以内の打牌だけ）:
    #   [牌, 受け入れ枚数, 和了確率, 良形の受け入れ]
    #   良形の受け入れ = 1向聴なら「引くと良い待ち（理論枚数5枚以上）のテンパイになる有効牌」の枚数、
    #                    テンパイなら「引いて切り替えると待ちが広がる牌」の枚数
    opts = [o for o in an.discards(hand, depth=1) if o.shanten == rec["sh_before"]]
    u = max(o.ukeire.total for o in opts)
    rec["wopts"] = [[o.discard, o.ukeire.total, round(probs[o.discard], 6), _good_ukeire(an, hand, o)]
                    for o in opts if o.ukeire.total >= u - RULE_WINDOW]
    if not rec["win_agree"]:
        rec["hand_w"] = counts_to_str(hand) + (f" +{rec['melds']}副露" if rec["melds"] else "")


RULE_WINDOW = 8


def _good_ukeire(an, hand14, opt):
    """人が数えられる「良形の受け入れ」（上の説明）。"""
    d = opt.discard
    hand = list(hand14)
    hand[d] -= 1
    uk = opt.ukeire
    if opt.shanten == 1:
        _nu, gs = an._second_step(hand, uk, {d: 1})
        return int(round((gs or 0.0) * uk.total))
    if opt.shanten != 0:
        return 0
    n = 0
    for t in range(N_TILES):
        if hand[t] >= 4 or t in uk.tiles:
            continue
        left = max(0, 4 - hand[t] - an.visible[t] - (t == d))
        if left == 0:
            continue
        hand[t] += 1
        better = False
        for d2 in range(N_TILES):
            if hand[d2] == 0 or d2 == t:
                continue
            hand[d2] -= 1
            if an.shanten(hand) == 0:
                ex = {d: 1}
                ex[d2] = ex.get(d2, 0) + 1
                if an.ukeire(hand, ex, base_shanten=0).total > uk.total:
                    better = True
            hand[d2] += 1
            if better:
                break
        hand[t] -= 1
        n += left if better else 0
    return n


def _hidden_tenpai(k: Kyoku, seat: int, tile: int, best, rec):
    """立直していない相手が実はテンパイ（ダマ・副露）か。牌譜には全員の手牌があるので、本当の状態が分かる。

    フリテン（待ちが自分の河にある）の相手は、ロンできないので数えない。役があるかは見ていない。
    """
    waits = set()
    n = 0
    for s in range(4):
        if s == seat or k.hidden[s] or k.riichi[s] or k.declaring[s]:
            continue
        h = k.hands[s]
        if sum(h) + 3 * k.melds[s] != 13 or min(h) < 0:
            continue
        an = Analyzer(k.melds[s])
        if an.shanten(h) != 0:
            continue
        w = set(an.ukeire(h).tiles)
        if not w or w & k.river[s]:
            continue
        n += 1
        waits |= w
    rec["dama_tenpai"] = n
    if n:
        rec["act_danger"] = tile in waits
        rec["best_danger"] = all(b in waits for b in best)       # 受け入れ最大の牌がどれも当たり牌
        rec["best_any_danger"] = any(b in waits for b in best)


def _value_reasons(k: Kyoku, seat: int, tile: int, e, hand, best, rec):
    """受け入れ最大を外した打牌が、打点（ドラ・赤・タンヤオ・染め手・役牌）の方を向いていたか。"""
    def value_tile(t):  # ドラか、切ると必ず赤5を切ることになる5
        return t in k.dora or (k.reds[seat][t] > 0 and k.reds[seat][t] >= hand[t])

    act_red = e["pai"].endswith("r")
    # 受け入れ最大の牌が全部ドラ・赤で、実際はそれ以外を切った（どれかがドラでなければ、ドラを残しつつ最大にできた）
    rec["keep_value"] = (all(value_tile(b) for b in best)
                         and not (tile in k.dora or act_red))
    yakuhai = set(DRAGONS) | {k.bakaze, k.jikaze[seat]}
    rec["yakuhai_keep"] = (all(b in yakuhai and hand[b] >= 2 for b in best)
                           and not (tile in yakuhai and hand[tile] >= 2))
    # タンヤオ: 実際の打牌の後のほうが么九牌が少なく、副露に么九牌がない
    yao = (0, 8, 9, 17, 18, 26) + tuple(range(27, 34))
    melds_ok = not any(t in yao for t in k.meld_tiles[seat])

    def yao_after(t):
        return sum(hand[y] for y in yao) - (t in yao)
    rec["tanyao"] = melds_ok and yao_after(tile) < min(yao_after(b) for b in best)
    # 染め手: 一番多い色と字牌で9枚以上、副露もその色か字牌だけ、実際は他の色を切り、最大の牌はその色か字牌
    per = [sum(hand[i * 9:(i + 1) * 9]) + sum(1 for t in k.meld_tiles[seat] if i * 9 <= t < (i + 1) * 9)
           for i in range(3)]
    d = max(range(3), key=lambda i: per[i])
    honors = sum(hand[27:]) + sum(1 for t in k.meld_tiles[seat] if t >= 27)
    in_d = lambda t: t >= 27 or d * 9 <= t < (d + 1) * 9  # noqa: E731
    rec["flush"] = (per[d] + honors >= 9 and all(in_d(t) for t in k.meld_tiles[seat])
                    and not in_d(tile) and all(in_d(b) for b in best))
