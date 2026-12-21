"""手本の打ち手の選び方（training/players.py、--learn-from ucb）のテスト。torch・riichienv なし、数秒。

  python tests/test_players.py

外した打ち手（Miai 系・pxr など）の手本の席が 0 になることを確かめます（ライセンスのため。NOTICE.md）。
"""
import gzip
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.players import PlayerSelector, bot_table  # noqa: E402

NAMES = {1: "strong", 2: "Miai B", 3: "pxr_7M_latest", 4: "weak", 5: "mid", 6: "rare"}


def make_data(root, games=400, seed=0):
    """打ち手 1〜5 が打つ対局（6 は数局だけ）。1 と 2 は強く、4 は弱い。"""
    rnd = random.Random(seed)
    skill = {1: 0.8, 2: 0.8, 3: 0.3, 4: -0.8, 5: 0.0, 6: 0.0}
    day = root / "2026-12-20"
    day.mkdir(parents=True)
    gs = []
    for i in range(games):
        bots = rnd.sample([1, 2, 3, 4, 5] + ([6] if i < 5 else []), 4)
        perf = sorted(bots, key=lambda b: -(skill[b] + rnd.gauss(0, 1)))
        uid = f"u{i}"
        players = [{"bot_id": b, "seat": s, "rank": perf.index(b) + 1,
                    "is_disconnected": i == 7 and s == 0, "is_penalized": False} for s, b in enumerate(bots)]
        gs.append({"game_uuid": uid, "player_count": 4, "players": players})
        ev = {"type": "start_game", "game_uuid": uid, "names": [NAMES[b] for b in bots]}
        name = f"g{i}" if i % 2 else f"other{i}"
        (day / f"{name}.json.gz").write_bytes(gzip.compress((json.dumps(ev) + "\n").encode()))
    # game_uuid の無い牌譜（ファイル名で引く）と、対局の情報が無い牌譜
    gs.append({"game_uuid": "byname", "player_count": 4, "players": [
        {"bot_id": b, "seat": s, "rank": s + 1} for s, b in enumerate([1, 2, 4, 5])]})
    (day / "byname.json.gz").write_bytes(gzip.compress(b'{"type":"start_game"}\n'))
    (day / "nogame.json.gz").write_bytes(gzip.compress(b'{"type":"start_game","game_uuid":"zzz"}\n'))
    (day / "games.json").write_text(json.dumps({"games": gs}))
    return sorted(day.glob("*.json.gz")), gs


def test_select():
    with tempfile.TemporaryDirectory() as d:
        files, gs = make_data(Path(d))
        sel = PlayerSelector(files, d, ucb_max=2.50, min_games=100, exclude_ids=[3], exclude_name="miai")
        assert sel.excluded == {2, 3}, sel.excluded                  # ID と名前の両方で外す
        assert 1 in sel.selected and 4 not in sel.selected and 6 not in sel.selected
        assert not (sel.selected & sel.excluded)
        assert sel.unmatched == 1                                     # 対局の情報が無い牌譜は使わない
        assert sel.seats(Path(d) / "2026-12-20" / "nogame.json.gz") == []
        assert sel.seats(Path(d) / "2026-12-20" / "byname.json.gz") == [0]   # ファイル名で引けて、打ち手1の席だけ
        assert sel.check_excluded(files) == {}                        # 外した打ち手の手本の席は 0
        for f in files:                                               # 1局ずつ見ても、手本の席は選んだ打ち手だけ
            bot_of = sel._bot_of.get(str(f), {})
            assert all(bot_of[s] in sel.selected for s in sel.seats(f))
        rep = sel.report(files[:-50], files[-50:])
        assert rep["excluded_with_seats"] == {} and rep["train_seats"] > 0
        assert {r["bot_id"] for r in rep["bots"] if r["selected"]} == sel.selected
        assert all(r["train_seats"] == 0 and r["valid_seats"] == 0 for r in rep["bots"] if r["excluded"])
        json.dumps(rep)
        # 外さなければ、強い Miai B（2）も選ばれる（外す指定が効いていることの裏）
        sel2 = PlayerSelector(files, d, ucb_max=2.50, min_games=100)
        assert 2 in sel2.selected and sel2.check_excluded(files) == {}
    print("打ち手の選び方と、外した打ち手の席が 0: OK")


def test_disconnected():
    with tempfile.TemporaryDirectory() as d:
        files, gs = make_data(Path(d))
        sel = PlayerSelector(files, d, ucb_max=9, min_games=1)
        g7 = [f for f in files if f.name == "g7.json.gz"][0]
        assert 0 not in sel.seats(g7)                                 # 切断した席は手本にしない
        assert len(sel.seats(g7)) == 3, sel.seats(g7)
    print("切断した席を使わない: OK")


def test_table():
    t = bot_table([[{"bot_id": 1, "rank": 1}, {"bot_id": 2, "rank": 4}],
                   [{"bot_id": 1, "rank": 3}, {"bot_id": 2, "rank": 2, "is_penalized": True}]])
    assert t[1]["n"] == 2 and t[1]["mean"] == 2 and t[2]["n"] == 1
    assert abs(t[1]["ucb"] - (2 + 1.96 * 1.0)) < 1e-9                # 分散 2、標準誤差 √(2/2) = 1
    print("平均順位と上限: OK")


if __name__ == "__main__":
    test_table()
    test_select()
    test_disconnected()
    print("すべて OK")
