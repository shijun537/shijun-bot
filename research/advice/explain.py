"""説明の文を文の型だけで作る（計画 3.3・3.5）。言語モデルで書き直さない。

決まり: 「AI はこう考えた」とは書かない。書くのは計算で分かる違いと、AI の選んだ手だけ。
出力の中の数字と牌は、事実の表にあるものだけ（check_text で確かめる。計画 5. の M1）。
"""

from __future__ import annotations

import re

from research.advice.confidence import ASSUMED_JA
from research.advice.facts import SHANTEN_JA, danger_text, form_note, name, score_situation

MARKS = ("◎", "○", "△", "▲", "▲")
DISCLAIMER = ["正しい手でも、この局で負けることはよくあります。",
              "AI の答えも外れることがあります。迷う局面ほど、答えが入れ替わりやすくなります。"]
RANK_LINE = "このおすすめは、自己対戦で順位を良くするよう学んだ AI の手で、長い目で見て平均の順位を良くする見込みの手です。"
TEXT_LIMIT = 200   # 候補の行を除いた字数の目安（記録だけ）


def candidates(main_ranked, probs, user=(), top=3, min_p=0.05, cap=5):
    """候補: 上位3つ＋確率5%以上＋利用者が迷っている手（最大5つ）。並びは主のモデルの順。"""
    order = [t for t, _ in main_ranked]
    pick = order[:top] + [t for t in order[top:] if probs.get(t, 0) >= min_p]
    for u in user:
        if u in order and u not in pick:
            pick.append(u)
    pick = sorted(dict.fromkeys(pick), key=order.index)
    if len(pick) > cap:                       # 利用者の手は必ず残し、残りを順位の高い順で埋める
        keep = [u for u in user if u in pick]
        rest = [t for t in pick if t not in keep][:max(0, cap - len(keep))]
        pick = sorted(rest + keep, key=order.index)
    return pick


def cand_line(pos, f):
    s = SHANTEN_JA.get(f["shanten"], f"{f['shanten']}向聴")
    parts = [f"{name(f['tile'])}  {s}{form_note(f)}"]
    if f["shanten"] >= 0 and f["uk_total"]:
        parts.append(f"受け入れ {f['uk_kinds']}種{f['uk_total']}枚")
    if f["danger"]:
        parts.append(danger_text(pos, f))
    return "。".join(parts) + "。"


def diff_sentences(pos, a, b, fav):
    """1位 a に有利な事実と、2位 b に有利な事実を両方書く。受け入れは同じ向聴数どうしでだけ比べる。"""
    na, nb = name(a["tile"]), name(b["tile"])
    out = []
    for side, x, y, nx in (("a", a, b, na), ("b", b, a, nb)):
        if fav.get("速さ") == side:
            if x["shanten"] != y["shanten"]:
                out.append(f"{nx} は{SHANTEN_JA.get(x['shanten'])}で、もう一方より聴牌に近い")
            else:
                out.append(f"{nx} は受け入れが{x['uk_total'] - y['uk_total']}枚多い")
        if fav.get("安全") == side:
            out.append(f"{nx} は{danger_text(pos, x)}")
        if fav.get("打点") == side:
            if x["dora_kept"] != y["dora_kept"]:
                out.append(f"{nx} はドラ（赤を含む）が{x['dora_kept']}枚残る")
            else:
                out.append(f"{nx} は{'・'.join(x['yaku'])}が残る")
    if not out:
        return f"計算で分かる違い（{na} と {nb}）: 向聴数・受け入れ・立直への安全さの分類・ドラの数に違いはありません。"
    return f"計算で分かる違い（{na} と {nb}）: " + "。".join(out) + "。"


def score_line(pos):
    s = score_situation(pos)
    if not s["south"]:
        return None
    parts = [f"点数: {s['place']}位"]
    if s["gap_above"] is not None:
        parts.append(f"上と{s['gap_above']}点差")
    if s["gap_below"] is not None:
        parts.append(f"下と{s['gap_below']}点差")
    return "、".join(parts) + ("（オーラス）" if s["orasu"] else "") + "。"


def render(pos, facts, main_ranked, probs, conf, main_name="it_01000", overall_non_discard=None):
    """説明の文（str）と、使った事実（dict）を返す。"""
    cands = candidates(main_ranked, probs, pos.get("user_candidates", []))
    top = cands[0]
    head = "おすすめ " + " ".join(f"{MARKS[i]}{name(t)}" for i, t in enumerate(cands))
    head += "   自信: " + ("AI も迷う局面です" if conf["hesitate"] else "迷う印なし")
    lines = [head, ""] + [cand_line(pos, facts[t]) for t in cands] + [""]
    body = []
    if len(main_ranked) > 1:
        second = main_ranked[1][0]
        body.append(diff_sentences(pos, facts[top], facts[second], conf["favors"]))
    who = "二つの AI とも" if not conf["split"] else f"もう一方の AI は {name(conf['sub_top'])}"
    body.append(f"AI は {name(top)} を選びました（{who}）。")
    if overall_non_discard:
        body.append(f"なお AI はこの場面で{overall_non_discard}を選びます（この版は打牌だけを扱います）。")
    sl = score_line(pos)
    if sl:
        body.append(sl)
    reasons = []
    if conf["hesitate"]:
        reasons.append("おすすめの一番目と二番目が、ほとんど同じくらいの手です。")
    if conf["split"]:
        reasons.append("打ち方の違う二つの AI で答えが分かれました。")
    if conf["unexplained"]:
        reasons.append(f"計算で分かる違いでは、AI が {name(top)} を選ぶ理由を説明できません。")
    if conf["rule_mismatch"]:
        reasons.append("学習したルールと順位の点の付け方が違うので、合わないことがあります。")
    for f in conf["assumed"]:
        reasons.append(f"{ASSUMED_JA[f]}が分からないとのことなので、仮定して計算しています。")
    if reasons:
        body.append(("自信が低い理由: " if conf["hesitate"] else "自信について: ") + "".join(reasons))
    tail = list(DISCLAIMER)
    if main_name.startswith("it_"):
        tail.insert(0, RANK_LINE)
    text = "\n".join(lines + body + [""] + tail)
    return text, {"candidates": cands, "body_chars": sum(len(x) for x in body)}


NUM_RE = re.compile(r"(?<!\d)\d+(?![\d萬筒索])")   # 牌の名前（5索など）の数字は牌として見る
FIXED_NUMBERS = set()           # 文の型には数字を書かない（数字は全部、事実の表から来る）
TILE_RE = re.compile(r"[1-9][萬筒索]|[東南西北白發中]")


def check_text(text, pos, facts, cands):
    """文の中の数字と牌が、事実の表にあるものだけか（M1）。食い違いの一覧を返す（空なら合格）。"""
    allowed = set(FIXED_NUMBERS)
    for t in cands:
        f = facts[t]
        allowed |= {str(f["uk_kinds"]), str(f["uk_total"]), str(f["dora_kept"])}
        if f.get("honor_seen") is not None and f["danger"]:
            allowed.add(str(f["honor_seen"]))
    shown = facts[cands[0]]
    for t in cands[1:]:
        allowed.add(str(abs(shown["uk_total"] - facts[t]["uk_total"])))
    s = score_situation(pos)
    allowed |= {str(s["place"]), str(s["gap_above"]), str(s["gap_below"])}
    bad = []
    body = text.replace(RANK_LINE, "")
    for n in NUM_RE.findall(body):
        if n not in allowed:
            bad.append(f"数字 {n}")
    ok_tiles = {name(t) for t in range(34) if pos["hand"][t]}
    for m in TILE_RE.findall(body):
        if m not in ok_tiles:
            bad.append(f"牌 {m}")
    return bad
