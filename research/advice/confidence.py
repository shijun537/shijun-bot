"""自信の材料（計画 3.4）。v0a は深読みをしないので、段の数は出さず「AI も迷う局面です」の印と理由の文だけ。

  c1 1位と2位の差（主のモデルの、合法の打牌だけのロジットの差）→ 線より小さければ「迷う」の印
  c2 2つのモデルの1位が違う                                     → 理由の文だけ（段・印は変えない）
  c3 欠けの確かめ                                               → v0a では行わない（牌譜ファイルには欠けが無い）
  c4 計算で分かる違いが1位を指さない                             → 理由の文だけ
  c5 学習したルールと違う・仮定した欄がある                       → 理由の文だけ
"""

from __future__ import annotations

from research.advice.facts import favors
from research.advice.position import RULES_OK

ASSUMED_JA = {"scores": "点数", "honba": "本場", "kyotaku": "供託"}


def margin(ranked):
    """ranked: [(牌, ロジット), ...] 大きい順。合法の打牌が1つなら None。"""
    return None if len(ranked) < 2 else float(ranked[0][1] - ranked[1][1])


def assess(pos, facts, main_ranked, sub_ranked, threshold):
    """自信の材料と理由の文の種類を返す（文そのものは explain.py が作る）。"""
    m = margin(main_ranked)
    top = main_ranked[0][0]
    second = main_ranked[1][0] if len(main_ranked) > 1 else None
    sub_top = sub_ranked[0][0] if sub_ranked else None
    fav = favors(facts[top], facts[second]) if second is not None else {}
    c4 = second is not None and not any(v == "a" for v in fav.values())
    shown_assumed = [f for f in pos.get("assumed_fields", []) if f == "scores"]
    return {
        "margin": m,
        "threshold": threshold,
        "hesitate": m is not None and threshold is not None and m < threshold,     # c1
        "split": sub_top is not None and sub_top != top,                          # c2
        "sub_top": sub_top,
        "missing_check": "not_run",                                               # c3（v0.5 で行う）
        "unexplained": c4,                                                        # c4
        "favors": fav,
        "rule_mismatch": pos["rule"] not in RULES_OK,                             # c5
        "assumed": shown_assumed,
    }


def threshold_from(margins, q=0.3):
    """直しの組の c1 の下から q の値（計画 3.4 の v0a: 記録だけの線。当たり外れは主張しない）。"""
    xs = sorted(x for x in margins if x is not None)
    if not xs:
        raise SystemExit("差の値が1つもありません。止めます。")
    return xs[min(len(xs) - 1, int(q * len(xs)))]
