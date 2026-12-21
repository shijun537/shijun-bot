"""Miai を卓に座らせるプレイヤー（training/miai_player.py）と、打ち比べの順位点のテスト。

  python tests/test_miai_player.py

mikiri・riichienv・torch は使いません（作り物のセッションと盤面で確かめます）。
本物の Miai との組み合わせは docs/HOLOJAN_TRAINING.md の手順で PC で確かめます。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training import duplicate as dup  # noqa: E402
from training.miai_player import MiaiPlayer, find_legal, parse_spec  # noqa: E402


class FakeAction:
    def __init__(self, mjai):
        self.mjai = mjai

    def to_mjai(self):
        return json.dumps(self.mjai)


class FakeObs:
    def __init__(self, seat, events, legal):
        self.player_id, self._events, self._legal = seat, events, legal

    def new_events(self):
        return [json.dumps(e) for e in self._events]

    def legal_actions(self):
        return self._legal


class FakeSession:
    def __init__(self, seat, bot, replies, log):
        self.seat, self.bot, self.replies, self.log = seat, bot, replies, log

    def feed(self, events):
        self.log.append((self.seat, [e["type"] for e in events]))
        r = self.replies.pop(0)
        if r == "error":
            raise RuntimeError("壊れた")
        return {"acted": r is not None, "reply": r}

    def close(self):
        pass


class FakeModel:
    def __init__(self, replies):
        self.replies, self.log, self.created = replies, [], 0

    def new_mjai_session(self, seat, bot):
        self.created += 1
        return FakeSession(seat, bot, self.replies, self.log)


def test_spec():
    assert parse_spec("miai:B") == ("B", None)
    assert parse_spec("miai:J@G:\\w\\riichi-4p-H-2612.safetensors") == ("J", "G:\\w\\riichi-4p-H-2612.safetensors")
    print("指定の読み方: OK")


def test_decide():
    d5 = {"type": "dahai", "actor": 0, "pai": "5pr", "tsumogiri": False}
    legal = [FakeAction({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False}),
             FakeAction({"type": "dahai", "actor": 0, "pai": "5pr", "tsumogiri": False})]
    model = FakeModel([d5, {"type": "dahai", "actor": 0, "pai": "9s"}, None])
    p = MiaiPlayer("B", model=model)
    start = [{"type": "start_kyoku"}, {"type": "tsumo", "actor": 0, "pai": "5pr"}]
    assert p.act(FakeObs(0, start, legal)) is legal[1]           # Miai の手を合法手から探す
    assert model.log[0] == (0, ["start_game", "start_kyoku", "tsumo"])  # start_game を最初に補う
    assert p.fallbacks == 0
    assert p.act(FakeObs(0, [{"type": "tsumo", "actor": 0, "pai": "1m"}], legal)) is legal[0]  # 無い手 → 最初の合法手
    assert p.fallbacks == 1
    pass_a = FakeAction({"type": "none"})
    pon = FakeAction({"type": "pon", "actor": 0, "target": 1, "pai": "3s", "consumed": ["3s", "3s"]})
    assert p.act(FakeObs(0, [{"type": "dahai", "actor": 1, "pai": "3s"}], [pon, pass_a])) is pass_a  # 判断なし → 見送り
    assert p.fallbacks == 1 and model.created == 1
    print("Miai の手を合法手にする: OK")


def test_error_and_games():
    model = FakeModel(["error", {"type": "none"}, None])
    p = MiaiPlayer("B", model=model)
    pass_a = FakeAction({"type": "none"})
    assert p.act(FakeObs(2, [{"type": "start_kyoku"}], [pass_a])) is pass_a
    assert p.errors == 1 and model.created == 2                   # 作り直して、最初から流し直す
    assert model.log[-1] == (2, ["start_game", "start_kyoku"])
    p.new_game()
    assert not p.sessions
    p.act_batch([(7, 1, FakeObs(1, [{"type": "start_kyoku"}], [pass_a]))])
    assert (7, 1) in p.sessions and model.created == 3
    p.new_game(7)
    assert not p.sessions
    print("エラーからの立て直しと対局の区切り: OK")


def test_find_legal_without_select():
    a = FakeAction({"type": "chi", "actor": 0, "target": 3, "pai": "4m", "consumed": ["5m", "3m"]})
    assert find_legal(FakeObs(0, [], [a]), {"type": "chi", "actor": 0, "target": 3, "pai": "4m", "consumed": ["3m", "5m"]}) is a
    print("鳴きの手の照合: OK")


def test_points():
    cfg = dup.holojan_points_config()
    assert cfg == {"uma": [15, 5, -5, -15], "start_points": 25000, "return_points": 25000}
    luck = {"haipai": [0, 0, 0, 0], "draw": [0, 0, 0, 0]}
    rec = dup.game_record((0, 2), [40000, 30000, 20000, 10000], [1, 2, 3, 4], luck, cfg)
    assert rec["points"] == [30.0, 10.0, -10.0, -30.0]
    assert rec["points_diff"] == (30 - 10) / 2 - (10 - 30) / 2 == 20
    plain = dup.game_record((0, 2), [40000, 30000, 20000, 10000], [1, 2, 3, 4], luck)
    assert "points_diff" not in plain                             # 天鳳ルールでは今までと同じ記録
    units = [[dict(rec, rank_diff=0.1 * i, score_diff=100 * i, points_diff=i)] for i in range(5)]
    res = dup.summarize(units)
    assert "points_diff" in res and abs(res["points_diff"]["duplicate"]["mean"] - 2) < 1e-9
    assert "points_diff" not in dup.summarize([[dict(plain)] for _ in range(3)])
    print("順位点の差: OK")


if __name__ == "__main__":
    test_spec()
    test_decide()
    test_error_and_games()
    test_find_legal_without_select()
    test_points()
    print("すべて OK")
