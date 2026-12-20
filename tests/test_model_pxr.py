"""pxr 型のモデル（training/model_pxr.py）を CPU で小さく確かめる（ネット接続なし、1〜2分）。

  python tests/test_model_pxr.py

1. 河のセルの表: 手で作った盤面で、立直宣言牌・立直の後・鳴かれた牌・手出し/ツモ切りが正しく入るか
2. RiichiEnv の本物の Observation から (244, 34) の特徴が作れて、モデルが 82 通りのロジットを返すか
3. 補助の頭（順位と収支の予測）を後から足せるか（training/model.py の PolicyNet と同じ使い方）
4. --arch pxr で学習 → 保存 → 読み込み → ルールの相手と1局打つ、が反則なく最後まで動くか
"""
import gzip
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training import evaluate, train  # noqa: E402
from training.model import ModelAgent, build, load  # noqa: E402
from training.model_pxr import (CELL_AFTER_RIICHI, CELL_AGO, CELL_CALLED, CELL_HAND, CELL_KIND, CELL_RED,  # noqa: E402
                                CELL_RIICHI_TILE, CELL_SEAT, PXR_ROWS, PRESETS, PxrNet, features_pxr, river_cells)


def check_river_cells():
    # 自分は席 2。席 0 は 3 枚目（1p = id 36）で立直、最後の手出しは 2 枚目。席 1 の 5mr（id 16）は席 3 に鳴かれた
    state = {
        "player_id": 2,
        "discards": [[0, 4, 36, 40], [16, 20], [], [108]],
        "riichi_sutehais": [36, None, None, None],
        "last_tedashis": [4, 20, None, None],
        "melds": [[], [], [], [{"meld_type": "Pon", "tiles": [16, 17, 18], "from_who": 1, "called_tile": 16}]],
    }
    cells, n = river_cells(state)
    assert n == 7, n
    rows = {(int(r[CELL_SEAT]), int(r[CELL_KIND]), int(r[CELL_AGO])): r for r in cells[:n]}
    s0 = (0 - 2) % 4                              # 席 0 は自分（席 2）から見て対面 = 2
    riichi = rows[(s0, 9, 1)]                     # 1p、席 0 の河で後ろから 2 枚目
    assert riichi[CELL_RIICHI_TILE] == 1 and riichi[CELL_AFTER_RIICHI] == 0 and riichi[CELL_HAND] == 1
    after = rows[(s0, 10, 0)]                     # 2p、立直の後のツモ切り
    assert after[CELL_AFTER_RIICHI] == 1 and after[CELL_HAND] == 1
    assert rows[(s0, 1, 2)][CELL_HAND] == 2       # 2m が最後の手出し
    assert rows[(s0, 0, 3)][CELL_HAND] == 0       # それより前は手出しかツモ切りかわからない
    red = rows[((1 - 2) % 4, 4, 1)]               # 席 1 の 5mr
    assert red[CELL_RED] == 1 and red[CELL_CALLED] == 1
    assert cells[0][CELL_AGO] == 0                # 新しい牌から順に並ぶ
    print("河のセルの表: OK")


def random_game_log(seed):
    from riichienv import GameRule, RiichiEnv
    from riichienv.agents import RandomAgent
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), seed=seed)
    agent, obs = RandomAgent(), env.reset()
    observations = []
    while not env.done():
        observations.extend(o for o in obs.values() if o.legal_actions())
        obs = env.step({s: agent.act(o) for s, o in obs.items()})
    return env.mjai_log, observations


def check_model(observations):
    torch.manual_seed(0)
    model = PxrNet(**PRESETS["tiny"]).eval()
    sample = observations[len(observations) // 2]
    x, m = features_pxr(sample)
    assert x.shape == (PXR_ROWS, 34) and x.dtype == np.float32 and m.shape == (82,)
    xs = torch.from_numpy(np.stack([features_pxr(o)[0] for o in observations[:16]]))
    ms = torch.from_numpy(np.stack([features_pxr(o)[1] for o in observations[:16]]))
    with torch.no_grad():
        logits = model(xs, ms)
    assert logits.shape == (16, 82) and torch.isfinite(logits[ms]).all()
    assert bool(ms.gather(1, logits.argmax(1, keepdim=True)).all()), "合法手以外を選んだ"

    model.enable_aux()
    assert model.config["aux"] is True
    with torch.no_grad():
        logits2, rank_logits, delta = model(xs, ms, with_aux=True)
    assert rank_logits.shape == (16, 4) and delta.shape == (16,)
    assert torch.allclose(logits, logits2)
    again = build(model.config)
    again.load_state_dict(model.state_dict())
    print("特徴・ロジット・補助の頭: OK")


def check_train_and_play(logs):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        data = d / "games4p" / "2026-12-19"
        data.mkdir(parents=True)
        for i, log in enumerate(logs):
            body = "".join(json.dumps(e) + "\n" for e in log)
            (data / f"g{i}.json.gz").write_bytes(gzip.compress(body.encode()))
        out = d / "run"
        train.main(["--data", str(d / "games4p"), "--out", str(out), "--arch", "pxr", "--preset", "tiny",
                    "--steps", "20", "--batch", "16", "--eval-every", "10", "--eval-batches", "2",
                    "--valid-ratio", "0.25", "--learn-from", "all"])
        model, ck = load(out / "best.pt")
        assert isinstance(model, PxrNet) and ck["config"]["arch"] == "pxr"
        train.main(["--data", str(d / "games4p"), "--out", str(d / "run2"), "--init", str(out / "last.pt"),
                    "--steps", "3", "--batch", "8", "--eval-every", "3", "--eval-batches", "1", "--valid-ratio", "0.25"])
        agent = ModelAgent(str(out / "best.pt"))
        assert agent.featurize is features_pxr
        res = d / "eval.json"
        evaluate.main(["--candidate", str(out / "best.pt"), "--opponent", "rule", "--games", "1", "--out", str(res)])
        assert json.loads(res.read_text())["games"] == 1
    print("学習・続きからの学習・対局: OK")


def main():
    check_river_cells()
    log0, observations = random_game_log(7)
    check_model(observations)
    check_train_and_play([log0] + [random_game_log(20 + i)[0] for i in range(3)])
    print("すべて OK")


if __name__ == "__main__":
    main()
