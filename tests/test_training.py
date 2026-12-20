"""学習の仕組みを CPU で小さく通して確かめる（ネット接続なし、数分）。

  python tests/test_training.py            学習・評価の流れ（pxr は使わない）
  python tests/test_training.py --pxr      学習したモデルを pxr とも1局打たせる（pxr-mahjong が要る）

牌譜は RiichiEnv でランダムに打たせた対局から作るので、強さは確かめません。
「読み込み → 学習 → 保存 → 読み込み → 対局」が反則なく最後まで動くことだけを確かめます。
"""
import gzip
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training import evaluate, train  # noqa: E402
from training.data import DecisionStream, final_scores, seats_to_learn  # noqa: E402


def random_game(seed):
    from riichienv import GameRule, RiichiEnv
    from riichienv.agents import RandomAgent
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), seed=seed)
    agent, obs = RandomAgent(), env.reset()
    while not env.done():
        obs = env.step({s: agent.act(o) for s, o in obs.items()})
    return env.mjai_log


def main():
    with_pxr = "--pxr" in sys.argv
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        data = d / "games4p" / "2026-12-19"
        data.mkdir(parents=True)
        for i in range(6):
            body = "".join(json.dumps(e) + "\n" for e in random_game(10 + i))
            (data / f"g{i}.json.gz").write_bytes(gzip.compress(body.encode()))

        ev = [{"type": "start_kyoku", "scores": [25000] * 4},
              {"type": "hora", "deltas": [-1000, 3000, -1000, -1000]}, {"type": "end_game"}]
        assert final_scores(ev) == [24000, 28000, 24000, 24000]
        assert len(seats_to_learn(data / "g0.json.gz", "top2")) == 2

        sample = next(iter(DecisionStream(sorted(data.glob("*.json.gz")), "all", shuffle_buffer=10)))
        assert sample[0].shape == (215, 34) and sample[1][sample[2]]
        print("場面の読み込み: OK")

        out = d / "run"
        train.main(["--data", str(d / "games4p"), "--out", str(out), "--preset", "tiny", "--steps", "30",
                    "--batch", "32", "--eval-every", "15", "--eval-batches", "3", "--valid-ratio", "0.2",
                    "--learn-from", "all"])
        assert (out / "best.pt").exists() and (out / "last.pt").exists()
        recs = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
        assert len(recs) == 2 and recs[0]["valid_n"] > 0, recs
        print("学習と保存: OK")

        train.main(["--data", str(d / "games4p"), "--out", str(d / "run2"), "--init", str(out / "last.pt"),
                    "--steps", "5", "--batch", "16", "--eval-every", "5", "--eval-batches", "1",
                    "--valid-ratio", "0.2"])
        print("続きからの学習: OK")

        res = d / "eval.json"
        evaluate.main(["--candidate", str(out / "best.pt"), "--opponent", "random", "--games", "2", "--out", str(res)])
        r = json.loads(res.read_text())
        assert r["games"] == 2 and 1 <= r["mean_rank"] <= 4
        print("ランダム相手の対局: OK")

        evaluate.main(["--candidate", str(out / "best.pt"), "--opponent", "rule", "--games", "1"])
        evaluate.main(["--candidate", str(out / "best.pt"), "--opponent", str(out / "last.pt"), "--games", "1"])
        print("ルールの相手・旧版のモデル相手の対局: OK")

        if with_pxr:
            evaluate.main(["--candidate", str(out / "best.pt"), "--opponent", "pxr", "--games", "1"])
            print("pxr 相手の対局: OK")
    print("すべて OK")


if __name__ == "__main__":
    main()
