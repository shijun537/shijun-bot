"""候補の打牌ごとの事実の表（計画 3.3）。どれも計算で確かめられるものだけ（標準ライブラリと tileeff）。

危険度は確率にせず、分類だけを出す（現物・筋・片筋・無筋、字牌は見えている枚数）。
分類の並び（SAFETY_RANK）は「一般に安全とされる順」で、c4（説明できない）と違いの行の向きを決めるのにだけ使う。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.routes import chiitoi_shanten, kokushi_shanten, regular_shanten  # noqa: E402
from tileeff import Analyzer  # noqa: E402
from tileeff.tiles import tile_name_ja  # noqa: E402

SIMPLES = {t for t in range(27) if t % 9 not in (0, 8)}
SHANTEN_JA = {-1: "和了形", 0: "聴牌", 1: "一向聴", 2: "二向聴", 3: "三向聴", 4: "四向聴", 5: "五向聴", 6: "六向聴",
              7: "七向聴", 8: "八向聴"}   # 文の型に数字を書かないため、漢数字で全部持つ
SAFETY_RANK = {"現物": 0, "筋": 1, "字牌2枚以上見え": 1, "片筋": 2, "字牌1枚以下見え": 2, "無筋": 3}
SEAT_JA = {1: "下家", 2: "対面", 3: "上家"}
WIN_PROB_MAX_SHANTEN = 1   # k枚以内の和了確率は、打った後が一向聴以内のときだけ出す（重いので）


def name(t):
    return tile_name_ja(t)


def yakuhai(pos):
    seat_wind = 27 + (pos["seat"] - pos["oya"]) % 4
    return {31, 32, 33, pos["bakaze"], seat_wind}


def honor_seen(pos, tile):
    """字牌を切るとき、切る牌のほかに見えている枚数（河・副露・ドラ表示牌と自分の手）。数牌は None。"""
    if tile < 27:
        return None
    return pos["visible"][tile] + pos["hand"][tile] - 1


def danger(pos, tile):
    """立直者ごとの分類 {席: 分類}。立直が無ければ {}。筋は立直者自身の河で見る（フリテンの決まりによるため）。"""
    out = {}
    for r in range(4):
        if r == pos["seat"] or not pos["riichi"][r]:
            continue
        if tile in set(pos["genbutsu"][r]):
            out[r] = "現物"
            continue
        if tile >= 27:
            seen = honor_seen(pos, tile)                    # 切る牌そのものは数えない
            out[r] = "字牌2枚以上見え" if seen >= 2 else "字牌1枚以下見え"
            continue
        own = {t for t, _ in pos["rivers"][r]}
        n = tile % 9 + 1
        low = tile - 3 if n >= 4 else None
        high = tile + 3 if n <= 6 else None
        sides = [s for s in (low, high) if s is not None]
        hit = [s for s in sides if s in own]
        if len(hit) == len(sides):
            out[r] = "筋"
        elif hit:
            out[r] = "片筋"
        else:
            out[r] = "無筋"
    return out


def score_situation(pos):
    sc = pos["scores"]
    me = pos["seat"]
    order = sorted(range(4), key=lambda s: (-sc[s], (s - pos["oya"]) % 4))
    place = order.index(me) + 1
    above = sc[order[place - 2]] - sc[me] if place > 1 else None
    below = sc[me] - sc[order[place]] if place < 4 else None
    return {"place": place, "gap_above": above, "gap_below": below,
            "orasu": pos["round"] in ("S4", "W4"), "south": pos["round"][0] in ("S", "W")}


def facts_for(pos):
    """{打てる牌の種類: 事実の dict}。"""
    hand = list(pos["hand"])
    melds = pos["melds"]
    an = Analyzer(melds=melds, visible=pos["visible"], forms="regular" if melds else "all")
    win = {}
    yh = yakuhai(pos)
    out = {}
    for d in range(34):
        if hand[d] == 0:
            continue
        hand[d] -= 1
        s = an.shanten(hand)
        uk = an.ukeire(hand, {d: 1}, base_shanten=s)
        forms = {"regular": regular_shanten(hand, melds)}
        if melds == 0:
            forms["chiitoi"] = chiitoi_shanten(hand)
            forms["kokushi"] = kokushi_shanten(hand)
        # 赤: 普通の5が残っていれば普通の5を切ったとみる
        reds_kept = sum(1 for r in pos["reds"] if not (r == d and hand[d] == 0))
        dora_kept = sum(hand[x] for x in pos["dora"]) + reds_kept
        tiles13 = [t for t in range(34) if hand[t]] + list(pos["meld_tiles"])
        yaku = []
        if any(hand[x] >= 2 for x in yh) or any(pos["meld_tiles"].count(x) >= 3 for x in yh):
            yaku.append("役牌")
        if all(t in SIMPLES for t in tiles13):
            yaku.append("断么九の形")
        if s == 0 and not pos["open_melds"]:
            yaku.append("立直できる")
        hand[d] += 1
        out[d] = {"tile": d, "shanten": s, "forms": forms, "uk_kinds": uk.kinds, "uk_total": uk.total,
                  "dora_kept": dora_kept, "yaku": yaku, "danger": danger(pos, d),
                  "honor_seen": honor_seen(pos, d)}
        if s <= WIN_PROB_MAX_SHANTEN:
            win[d] = None
    if win:
        k_probs = an.win_probs(hand, 1)
        for d in win:
            out[d]["win_prob"] = round(k_probs[d], 3)
    return out


def form_note(f):
    """最小の向聴数が通常の手でなく七対子・国士の形のときの注記。"""
    s = f["shanten"]
    if f["forms"]["regular"] == s:
        return ""
    if f["forms"].get("chiitoi") == s:
        return "（七対子の形で）"
    return "（国士無双の形で）"


def worst_danger(f):
    if not f["danger"]:
        return None
    return max(SAFETY_RANK[c] for c in f["danger"].values())


def danger_text(pos, f):
    parts = []
    for r, c in sorted(f["danger"].items()):
        rel = SEAT_JA[(r - pos["seat"]) % 4]
        # 字牌の分類名には数字が入るので、文には事実の表の枚数（honor_seen）で書く（12/25 の M1 の外れの直し）
        label = c if not c.startswith("字牌") else f"字牌（ほかに{f['honor_seen']}枚見え）"
        parts.append(f"{rel}の立直に{label}")
    return "、".join(parts)


def favors(a, b):
    """1位 a と2位 b の事実を比べ、項目ごとにどちらに有利か（"a" / "b" / None）を返す。"""
    res = {}
    if a["shanten"] != b["shanten"]:
        res["速さ"] = "a" if a["shanten"] < b["shanten"] else "b"
    elif a["uk_total"] != b["uk_total"]:
        res["速さ"] = "a" if a["uk_total"] > b["uk_total"] else "b"
    else:
        res["速さ"] = None
    wa, wb = worst_danger(a), worst_danger(b)
    res["安全"] = None if wa is None or wa == wb else ("a" if wa < wb else "b")
    if a["dora_kept"] != b["dora_kept"]:
        res["打点"] = "a" if a["dora_kept"] > b["dora_kept"] else "b"
    elif len(a["yaku"]) != len(b["yaku"]):
        res["打点"] = "a" if len(a["yaku"]) > len(b["yaku"]) else "b"
    else:
        res["打点"] = None
    return res
