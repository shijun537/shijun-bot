"""R2 の決まりの層（holojan/r2-guard-plan-20261225.md、v1）。

南4局・子・ラス目で、七対子の聴牌が取れ、黙聴ではどう和了ってもラスのまま半荘が終わり、立直なら着順が上がる
和了があるときだけ、立直を選ばせる。それ以外はモデルの手をそのまま返す。

判定の計算（r2_candidates）は標準ライブラリと tileeff だけで動き、自動の問（autobench.py）の R2 と牌譜の数え上げ
（guard_check.py）も同じ関数を使う。GuardedAgent は riichienv の Observation から入力を作って包む。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.bench import ko_value, place_of  # noqa: E402
from research.chiitoitsu.routes import YAOCHU, all_shanten, regular_shanten  # noqa: E402

FIVES = (4, 13, 22)
HONORS = set(range(27, 34))
SIMPLES = set(range(34)) - set(YAOCHU)
LAST_DRAWS = 4        # 山の残りがこれ以下なら、黙聴でも海底・河底の1翻がつきうると見る


def chiitoi_wait(hand13):
    """七対子の聴牌（6対子＋1枚、同じ牌4枚なし）なら待ちの牌、そうでなければ None。"""
    if sum(1 for c in hand13 if c == 2) == 6 and sum(1 for c in hand13 if c == 1) == 1 and max(hand13) <= 2:
        return next(t for t in range(34) if hand13[t] == 1)
    return None


def chiitoi_han(hand14, dora, n_red):
    """七対子の翻（リーチ・ツモ・裏は呼ぶ側で足す）。字一色は役満（13翻として扱う）。

    七対子2 ＋ ドラ ＋ 赤 ＋ 断么九1 ＋ 混老頭2 ＋ 混一色3・清一色6（門前）。
    """
    kinds = [t for t in range(34) if hand14[t]]
    if all(t in HONORS for t in kinds):
        return 13
    han = 2 + sum(hand14[d] for d in dora) + n_red
    if all(t in SIMPLES for t in kinds):
        han += 1
    if all(t in YAOCHU for t in kinds):
        han += 2
    suits = {t // 9 for t in kinds if t < 27}
    if len(suits) == 1:
        han += 6 if all(t < 27 for t in kinds) else 3
    return han


def win_results(scores, seat, oya, han, honba, kyotaku, riichi):
    """子の和了の形ごとに (着順, 和了ったあとの点数) を返す。riichi=True なら自分の立直棒を出してから和了る。"""
    out = {}
    sc0 = list(scores)
    if riichi:
        sc0[seat] -= 1000
    pot = kyotaku * 1000 + (1000 if riichi else 0)
    ron, _ = ko_value(han)
    for src in range(4):
        if src == seat:
            continue
        sc = list(sc0)
        sc[seat] += ron + 300 * honba + pot
        sc[src] -= ron + 300 * honba
        out[f"ron_from_{src}"] = (place_of(sc, seat), sc)
    _, (ko, oy) = ko_value(han + 1)          # 門前ツモ
    sc = list(sc0)
    for s in range(4):
        if s == seat:
            continue
        pay = (oy if s == oya else ko) + 100 * honba
        sc[s] -= pay
        sc[seat] += pay
    sc[seat] += pot
    out["tsumo"] = (place_of(sc, seat), sc)
    return out


def ends(sc):
    """和了ったあと半荘が終わるか（南4局・子の和了）: トップが 30000点以上か、誰かが0点未満。"""
    return max(sc) >= 30000 or min(sc) < 0


def r2_candidates(hand14, reds14, scores, seat, oya, round_, honba, kyotaku, dora, visible, wall, strict=True):
    """決まりが動く打牌の一覧。空なら動かない。

    hand14: 14枚の枚数34個（副露なし）。reds14: 手にある赤5の種類（5m=4, 5p=13, 5s=22）。
    scores: 今の点数（局の中で成立した立直棒を引いたもの）。kyotaku: 今の供託の本数（同じく足したもの）。
    visible: 見えている牌の枚数34個（河・副露・ドラ表示牌。自分の手は含めない）。
    strict=False にすると「黙聴の和了で着順が変わらない」を問わない（自動の問の R2c を拾うため）。
    返り値: [{"discard", "keep_red", "wait", "wait_left", "han_dama", "up_without_ura"}, ...]（選ぶ順に並べる）
    """
    if round_ != "S4" or seat == oya or sum(hand14) != 14 or place_of(scores, seat) != 4:
        return []
    if all_shanten(list(hand14)) == -1:
        return []                            # もう和了形
    cands = []
    for d in range(34):
        if hand14[d] == 0:
            continue
        h13 = list(hand14)
        h13[d] -= 1
        if regular_shanten(h13) == 0:
            return []                        # 通常の手で聴牌が取れる14枚では動かない（モデルに任せる）
        wait = chiitoi_wait(h13)
        if wait is None:
            continue
        # 赤5: 切る牌が5の種類なら、赤でない牌が手にあれば赤を残す（赤でない5を切る）
        n_d = hand14[d]
        keep_red = d in reds14 and n_d >= 2
        reds13 = [r for r in reds14 if r != d or keep_red]
        h14w = list(h13)
        h14w[wait] += 1
        han = chiitoi_han(h14w, dora, len(reds13))
        left = 4 - h13[wait] - visible[wait]
        if left <= 0:
            continue
        # 黙聴で翻が増えうる場合（和了牌が赤5、海底・河底）も黙聴が上がりうる側に数える
        dama_hans = [han]
        if wait in FIVES and wait not in reds14:
            dama_hans.append(han + 1)
        if wall <= LAST_DRAWS:
            dama_hans.append(han + 1)
        dama_ok = True
        for h in set(dama_hans):
            for place, sc in win_results(scores, seat, oya, h, honba, kyotaku, False).values():
                if (strict and place != 4) or not ends(sc):
                    dama_ok = False
        if not dama_ok:
            continue
        up0 = any(p < 4 for p, _ in win_results(scores, seat, oya, han + 1, honba, kyotaku, True).values())
        up2 = any(p < 4 for p, _ in win_results(scores, seat, oya, han + 3, honba, kyotaku, True).values())
        if not (up0 or up2):
            continue
        cands.append({"discard": d, "keep_red": keep_red, "wait": wait, "wait_left": left, "han_dama": han,
                      "up_without_ura": up0})
    cands.sort(key=lambda c: (not c["up_without_ura"], -c["wait_left"], c["discard"]))
    return cands


# ---- riichienv の Observation から使う形（PC）

RED_IDS = {16: 4, 52: 13, 88: 22}     # 136の番号の赤5（riichienv。段0・段1 で確かめる）


class SeatState:
    """1つの席の、今の局の状態（obs.new_events() を積み上げる）。"""

    def __init__(self):
        self.events = []
        self.after = None          # ダブロンの2つ目の和了を確かめるときの、1つ目の和了のあとの点数
        self.checks = []           # 点数の突き合わせ: (合ったか, 確かめられたか)

    def feed(self, events):
        for e in events:
            t = e.get("type")
            if t == "start_kyoku":
                self.events = []
                self.after = None
            elif t in ("hora", "ryukyoku"):
                self._check(e)
            self.events.append(e)

    def _check(self, e):
        """和了・流局のイベントの点数（scores − deltas）と、積み上げた点数を比べる（段5 の突き合わせ）。"""
        sc, de = e.get("scores"), e.get("deltas")
        if not (isinstance(sc, list) and isinstance(de, list) and len(sc) == 4 and len(de) == 4):
            self.checks.append((None, False))
            return
        before = [a - b for a, b in zip(sc, de)]
        mine = self.after
        if mine is None:
            snap = self.snapshot(None)
            mine = snap["scores"] if snap else None
        self.checks.append((mine == before, mine is not None))
        self.after = list(sc)

    def snapshot(self, seat):
        """今の局の {round, oya, honba, scores（成立した立直棒を引いた点数）, kyotaku, dora, visible, wall}。無ければ None。"""
        from research.chiitoitsu.replay import _apply, walk
        if not self.events or self.events[0].get("type") != "start_kyoku":
            return None
        start = self.events[0]
        scores = list(start.get("scores") or [])
        if len(scores) != 4:
            return None
        kyotaku = start.get("kyotaku", 0)
        k = last = None
        for k, _, e in walk(self.events):
            last = e
            if e.get("type") == "reach_accepted":
                scores[e["actor"]] -= 1000
                kyotaku += 1
        if k is None:
            return None
        if last is not None and last.get("type") != "start_kyoku":
            _apply(k, last)                  # walk は当てる前の状態を渡すので、最後のイベントも当てる
        return {"round": k.round, "oya": k.oya, "honba": start.get("honba", 0), "scores": scores,
                "kyotaku": kyotaku, "dora": sorted(set(k.dora)), "visible": list(k.visible), "wall": k.wall}


def _as_dict(e):
    import json
    if isinstance(e, dict):
        return e
    return json.loads(e)


class GuardedAgent:
    """モデル（act(obs) を持つもの）を包み、R2 の場面だけ立直を選ばせる。"""

    def __init__(self, inner, name=None, action_type=None):
        self.inner = inner
        self._at = action_type             # テスト用（riichienv が無い所で ActionType の代わりを渡す）
        self.name = name or f"guard:r2:{getattr(inner, 'name', inner)}"
        self.states = {}       # 席 -> SeatState
        self.pending = {}      # 席 -> 立直のあとに選ぶ打牌の候補
        self.fired = 0         # 立直を選ばせた回数
        self.not_found = 0     # 決まりの手が合法手に見つからなかった回数（0 のはず）
        self.fallbacks = 0
        self.errors = 0
        self.score_checked = 0     # 点数を突き合わせた回数
        self.score_mismatch = 0    # 合わなかった回数（0 のはず）

    def new_game(self, *args):
        self.states.clear()
        self.pending.clear()
        if hasattr(self.inner, "new_game"):
            self.inner.new_game(*args)

    def act(self, obs):
        ActionType = self._at
        if ActionType is None:
            from riichienv import ActionType
        seat = obs.player_id
        st = self.states.setdefault(seat, SeatState())
        n0 = len(st.checks)
        st.feed([_as_dict(e) for e in obs.new_events()])
        for ok, checked in st.checks[n0:]:
            self.score_checked += checked
            self.score_mismatch += checked and not ok
            self._write({"type": "score_check", "seat": seat, "ok": ok, "checked": checked})
        model_action = self.inner.act(obs)
        self.fallbacks = getattr(self.inner, "fallbacks", 0)
        legal = obs.legal_actions()
        if seat in self.pending:                 # 立直を選んだあとの打牌
            cands = self.pending.pop(seat)
            if model_action.action_type == ActionType.DISCARD and int(model_action.tile) // 4 in {
                    c["discard"] for c in cands}:
                return model_action
            for c in cands:
                for a in legal:
                    if a.action_type == ActionType.DISCARD and int(a.tile) // 4 == c["discard"] and (
                            not c["keep_red"] or int(a.tile) not in RED_IDS):
                        return a
            self.not_found += 1
            self.errors = self.not_found
            self._write({"type": "not_found", "seat": seat})
            return model_action
        riichi = [a for a in legal if a.action_type == ActionType.RIICHI]
        if not riichi or model_action.action_type == ActionType.RIICHI:
            return model_action
        snap = st.snapshot(seat)
        if snap is None:
            return model_action
        hand = [0] * 34
        reds = []
        for t in obs.hand:
            hand[int(t) // 4] += 1
            if int(t) in RED_IDS:
                reds.append(RED_IDS[int(t)])
        vis = [min(v, 4 - h) for v, h in zip(snap["visible"], hand)]
        cands = r2_candidates(hand, reds, snap["scores"], seat, snap["oya"], snap["round"], snap["honba"],
                              snap["kyotaku"], snap["dora"], vis, snap["wall"])
        if not cands:
            return model_action
        self.fired += 1
        self._log(seat, snap, cands)
        # 立直の手が打牌つき（宣言牌を選ぶ形）なら、候補の打牌の立直を選ぶ。打牌なしなら、次の判断で打牌を選ぶ
        with_tile = [a for a in riichi if getattr(a, "tile", None) is not None]
        if with_tile:
            for c in cands:
                for a in with_tile:
                    if int(a.tile) // 4 == c["discard"] and (not c["keep_red"] or int(a.tile) not in RED_IDS):
                        return a
            self.not_found += 1
            self.errors = self.not_found
            self._write({"type": "not_found", "seat": seat})
            return model_action
        self.pending[seat] = cands
        return riichi[0]

    def _log(self, seat, snap, cands):
        self._write({"type": "fired", "seat": seat, "scores": snap["scores"], "round": snap["round"],
                     "kyotaku": snap["kyotaku"], "cands": cands})

    def _write(self, rec):
        """環境変数 R2_GUARD_LOG があれば1行ずつ書き足す（打ち比べは別のプロセスで動くので、数はここから数える）。"""
        import json
        import os
        path = os.environ.get("R2_GUARD_LOG")
        if path:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
