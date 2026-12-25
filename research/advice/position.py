"""局面の表（打牌の番の1局面）を作り、要る欄を確かめる（標準ライブラリと tileeff だけ）。

局面の表は JSON にできる dict。欄（計画 3.1）:
  hand        自分の手牌（打牌の番の14枚、34種の枚数）            必須
  reds        手牌にある赤5の種類（5m=4, 5p=13, 5s=22）           必須（無ければ []）
  melds       自分の副露の数                                       必須
  meld_tiles  自分の副露の牌（ないなら []）                          必須
  open_melds  チー・ポン・明槓をしたか                              必須
  dora        ドラの牌の種類（表示牌ではなくドラそのもの）           必須
  bakaze      場風（27=東 … 30=北）                                 必須
  seat, oya   自分の席・親の席（0〜3）                              必須
  round       "E1"〜"S4" など                                       必須
  scores      4人の点数（この局の始め。立直棒は引かない）            必須（「分からない」と答えたときだけ東場で仮定）
  honba, kyotaku                                                    あるとよい（無ければ 0 と仮定）
  riichi      4人が立直しているか                                   必須
  genbutsu    立直者ごとの現物の牌（立直者の河と、立直のあと誰かが切った牌）  立直があれば必須
  rivers      4人の河 [[牌, 立直の宣言牌か], ...]                   立直があれば必須（筋の判定に立直者の河を使う）
  visible     見えている牌（河・副露・ドラ表示牌。自分の手は含めない）34種   必須
  turn, wall  巡目と山の残り                                         あるとよい（無ければ河の枚数から数える）
  rule        "tenhou-4p" など                                       必須（3人打ちは断る）
  assumed_fields  仮定で埋めた欄の一覧（読む側が仮定を見分ける）
  user_candidates 利用者が迷っている手（牌の種類）                   あるとよい
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.replay import red_kinds, walk  # noqa: E402
from tileeff.tiles import mjai_to_tile  # noqa: E402

RULES_OK = ("tenhou-4p",)          # 学習したルール。ほかの4人打ちは「ルールのずれ」として理由に書く
RULES_4P = ("tenhou-4p", "mahjongsoul-4p", "holojan-4p", "other-4p")

# 欄 → 無いときに聞くこと（聞き返しの一覧に出す文）
ASK = {
    "hand": "自分の手牌（打牌の番の14枚。赤5があればそれも）を教えてください。",
    "reds": "手牌に赤5はありますか。",
    "melds": "鳴いた牌（副露）はありますか。",
    "meld_tiles": "鳴いた牌（副露）はありますか。",
    "open_melds": "鳴いた牌（副露）はありますか。",
    "dora": "ドラ表示牌を教えてください。",
    "bakaze": "何局目か（東1局、南3局など）を教えてください。",
    "round": "何局目か（東1局、南3局など）を教えてください。",
    "seat": "自分の席と親の席を教えてください。",
    "oya": "自分の席と親の席を教えてください。",
    "scores": "4人の点数を教えてください。分からなければ「分からない」で大丈夫です（東場だけ、25000点ずつとして計算します）。",
    "riichi": "立直している人はいますか。",
    "genbutsu": "立直した人の河（宣言牌の位置と、そのあとほかの人が切った牌が分かるように）を教えてください。",
    "rivers": "立直した人の河（宣言牌の位置と、そのあとほかの人が切った牌が分かるように）を教えてください。",
    "visible": "4人の河と鳴いた牌、ドラ表示牌が見える画面を送ってください。",
    "rule": "どのゲームのどのルールですか（4人打ち・3人打ちも）。",
}
ALWAYS_ASK = "どの手とどの手で迷っていますか（なければ大丈夫です）。"
REQUIRED = ("hand", "reds", "melds", "meld_tiles", "open_melds", "dora", "bakaze", "seat", "oya", "round",
            "scores", "riichi", "visible", "rule")


class NeedInfo(Exception):
    """要る欄が無い。questions を聞き返す（1回にまとめて）。stop=True なら聞いても進められない（例: 3人打ち）。"""

    def __init__(self, missing, questions, stop=False):
        super().__init__("、".join(missing))
        self.missing = missing
        self.questions = questions
        self.stop = stop


def validate(pos, unknown=()):
    """要る欄を確かめる。足りなければ NeedInfo。

    unknown: 利用者が「分からない」と答えた欄。scores だけは東場なら 25000点ずつと仮定して進め、
    assumed_fields に載せる（黙って埋めない。loops.md の決まり1）。返り値は確かめ・仮定を当てた新しい dict。
    """
    p = dict(pos)
    p.setdefault("assumed_fields", [])
    p["assumed_fields"] = list(p["assumed_fields"])
    if p.get("rule") is not None and p["rule"] not in RULES_4P:
        raise NeedInfo(["rule"], ["3人打ちと、このルールにはまだ対応していません。"], stop=True)
    missing = [f for f in REQUIRED if p.get(f) is None]
    if "scores" in missing and "scores" in unknown:
        if str(p.get("round", "")).startswith("E"):
            p["scores"] = [25000] * 4
            p["assumed_fields"].append("scores")
            missing.remove("scores")
        else:
            raise NeedInfo(["scores"], ["南場からは点数で答えが変わるので、点数が分からないと計算できません。"], stop=True)
    if p.get("riichi") and any(p["riichi"]):
        for f in ("genbutsu", "rivers"):
            if p.get(f) is None:
                missing.append(f)
    for f, default in (("honba", 0), ("kyotaku", 0)):
        if p.get(f) is None:
            p[f] = default
            p["assumed_fields"].append(f)
    if missing:
        qs = []
        for f in missing:
            if ASK[f] not in qs:
                qs.append(ASK[f])
        qs.append(ALWAYS_ASK)
        raise NeedInfo(missing, qs)
    if sum(p["hand"]) + 3 * p["melds"] != 14 or min(p["hand"]) < 0 or max(p["hand"]) > 4:
        raise NeedInfo(["hand"], ["手牌の枚数が合いません。打牌の番の14枚（鳴きがあれば残りの枚数）を教えてください。"])
    if p.get("turn") is None:
        p["turn"] = len((p.get("rivers") or [[]] * 4)[p["seat"]]) + 1
    p.setdefault("user_candidates", [])
    return p


def positions_in_game(events, path="", gid=""):
    """1半荘の牌譜から、見えている手の打牌の場面を全部、局面の表にして返す（立直の宣言牌と立直後の打牌は除く）。"""
    out = []
    for k, ky, e in walk(events):
        if e.get("type") != "dahai":
            continue
        a = e["actor"]
        hand = k.hands[a]
        if k.hidden[a] or k.riichi[a] or k.declaring[a] or sum(hand) + 3 * k.melds[a] != 14 or min(hand) < 0:
            continue
        sc = k.start.get("scores")
        vis = [min(v, 4 - h) for v, h in zip(k.visible, hand)]
        riichi = [bool(x) for x in k.riichi]
        pos = {
            "hand": list(hand), "reds": red_kinds(k, a), "melds": k.melds[a], "meld_tiles": list(k.meld_tiles[a]),
            "open_melds": bool(k.open_melds[a]), "dora": sorted(set(k.dora)), "bakaze": k.bakaze,
            "seat": a, "oya": k.oya, "round": k.round, "scores": list(sc) if sc else None,
            "honba": k.start.get("honba", 0), "kyotaku": k.start.get("kyotaku", 0), "riichi": riichi,
            "genbutsu": [sorted(k.safe[s]) if riichi[s] else [] for s in range(4)],
            "rivers": [list(map(list, r)) for r in k.river_seq], "visible": vis,
            "turn": k.discards[a] + 1, "wall": k.wall, "rule": "tenhou-4p", "assumed_fields": [],
            "user_candidates": [],
        }
        out.append({"file": str(path), "g": gid, "ky": ky, "seat": a, "dahai_n": k.dahai_n[a],
                    "observed": mjai_to_tile(e["pai"]), "position": pos})
    return out


def shape_report(rows):
    """道具の最初に、読んだ記録の欄と件数を書き出す（loops.md の決まり3）。要る欄が無い記録があれば止める。"""
    fields, bad = {}, 0
    for r in rows:
        p = r.get("position", r)
        for f in p:
            fields[f] = fields.get(f, 0) + 1
        if any(p.get(f) is None for f in REQUIRED):
            bad += 1
    print(f"局面 {len(rows)} 件。欄と件数: {dict(sorted(fields.items()))}")
    if bad:
        raise SystemExit(f"要る欄が欠けた局面が {bad} 件あります。止めます（loops.md の決まり1）。")
    return fields
