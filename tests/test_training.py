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

sys.path.insert(0, str(ROOT / "tools"))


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
        assert sample[3] in (0, 1, 2, 3) and isinstance(sample[4], int)
        print("場面の読み込み: OK")

        # 最終順位と局の収支の答え: 4席の順位がそろい、局ごとの収支の合計が局の点の動きと合う
        from build_dataset import _kyokus, final_ranks, iter_decisions
        for f in sorted(data.glob("*.json.gz")):
            ks = _kyokus(f)
            assert sorted(final_ranks(ks)) == [0, 1, 2, 3]
            last = list(ks[-1].game_end_scores or ks[-1].end_scores)
            best = max(range(4), key=lambda s: (last[s], -s))
            assert final_ranks(ks)[best] == 0
            for seat, _, _, rank, delta in iter_decisions(f, [0], with_labels=True):
                assert rank == final_ranks(ks)[0] and abs(delta) <= 200000
        print("最終順位と局の収支の答え: OK")

        out = d / "run"
        train.main(["--data", str(d / "games4p"), "--out", str(out), "--preset", "tiny", "--steps", "30",
                    "--batch", "32", "--eval-every", "15", "--eval-batches", "3", "--valid-ratio", "0.2",
                    "--learn-from", "all"])
        assert (out / "best.pt").exists() and (out / "last.pt").exists()
        recs = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
        assert len(recs) == 2 and recs[0]["valid_n"] > 0, recs
        print("学習と保存: OK")

        # 手本を打ち手で選ぶ（--learn-from ucb）: 外した打ち手（ここでは bot 2）の手本の席が 0
        gs = []
        for i, f in enumerate(sorted(data.glob("g*.json.gz"))):
            ranks = final_ranks(_kyokus(f))
            gs.append({"game_id": f.name.split(".", 1)[0], "player_count": 4,
                       "players": [{"bot_id": (i + s) % 5 + 1, "seat": s, "rank": ranks[s] + 1} for s in range(4)]})
        (data / "games.json").write_text(json.dumps({"games": gs}))
        from training.players import PlayerSelector
        sel = PlayerSelector(sorted(data.glob("*.json.gz")), d / "games4p", ucb_max=9, min_games=1, exclude_ids=[2])
        for f in sorted(data.glob("*.json.gz")):
            seats = seats_to_learn(f, "ucb", sel)
            assert seats and all(sel._bot_of[str(f)][s] != 2 for s in seats)
        ucb = d / "run_ucb"
        train.main(["--data", str(d / "games4p"), "--out", str(ucb), "--preset", "tiny", "--steps", "10",
                    "--batch", "16", "--eval-every", "10", "--eval-batches", "2", "--valid-ratio", "0.2",
                    "--learn-from", "ucb", "--valid-learn-from", "all", "--min-games", "1", "--ucb-max", "9",
                    "--exclude-ids", "2"])
        rep = json.loads((ucb / "players.json").read_text(encoding="utf-8"))
        assert rep["excluded_with_seats"] == {} and rep["rule"]["excluded_ids"] == [2]
        assert all(r["train_seats"] == 0 and r["valid_seats"] == 0 for r in rep["bots"] if r["bot_id"] == 2)
        assert rep["train_seats"] > 0 and (ucb / "best.pt").exists()
        print("打ち手で選ぶ手本（--learn-from ucb）と、外した打ち手の席が 0: OK")

        train.main(["--data", str(d / "games4p"), "--out", str(d / "run2"), "--init", str(out / "last.pt"),
                    "--steps", "5", "--batch", "16", "--eval-every", "5", "--eval-batches", "1",
                    "--valid-ratio", "0.2"])
        print("続きからの学習: OK")

        # 何を読んで学んだかの記録（run-record.json）
        import hashlib
        import shutil

        def sha(p):
            return hashlib.sha256(Path(p).read_bytes()).hexdigest()
        first = json.loads((out / "run-record.json").read_text(encoding="utf-8"))["runs"]
        assert len(first) == 1 and first[0]["kind"] == "imitation" and first[0]["init"] is None
        assert "commit" in first[0]["git"] and first[0]["args"]["steps"] == 30
        dd = first[0]["data"]
        assert list(dd["dates"]) == ["2026-12-19"] and dd["games"] == 6, dd
        day = dd["dates"]["2026-12-19"]
        assert day["train"] >= 5 and day["valid"] >= 1 and day["games_json"] is None   # games.json はまだ無かった
        r2 = json.loads((d / "run2" / "run-record.json").read_text(encoding="utf-8"))["runs"][0]
        assert r2["data"]["dates"]["2026-12-19"]["games_json"]["sha256"] == sha(data / "games.json")
        assert r2["init"]["sha256"] == sha(out / "last.pt") and r2["init"]["data_dates"] == ["2026-12-19"]
        train.main(["--data", str(d / "games4p"), "--out", str(d / "run2"), "--init", str(out / "last.pt"),
                    "--steps", "1", "--batch", "16", "--eval-every", "1", "--eval-batches", "1"])
        assert len(json.loads((d / "run2" / "run-record.json").read_text(encoding="utf-8"))["runs"]) == 2
        old = d / "old" / "2026-12-12"
        old.mkdir(parents=True)
        for f in sorted(data.glob("g*.json.gz"))[:2]:
            shutil.copy(f, old / f.name)
        try:
            train.main(["--data", str(d / "old"), "--out", str(d / "run_old"), "--steps", "1"])
            raise AssertionError("CC BY 4.0 より前の牌譜で学習を始めてしまった")
        except SystemExit as e:
            assert "2026-12-12" in str(e), e
        assert not (d / "run_old").exists()
        print("読んだ牌譜の記録（日付・局数・games.json・出発点の重み）と、12/13 より前の牌譜で止まる: OK")

        aux = d / "run_aux"
        train.main(["--data", str(d / "games4p"), "--out", str(aux), "--preset", "tiny", "--steps", "30",
                    "--batch", "32", "--eval-every", "15", "--eval-batches", "3", "--valid-ratio", "0.2",
                    "--learn-from", "all", "--aux"])
        rec = json.loads((aux / "log.jsonl").read_text().splitlines()[-1])
        assert 0 <= rec["valid_rank_acc"] <= 1 and rec["valid_delta_mae"] >= 0, rec
        from training.model import load
        m, ck = load(aux / "best.pt")
        assert m.aux_head is not None and ck["aux"] is True
        train.main(["--data", str(d / "games4p"), "--out", str(d / "run_aux2"), "--init", str(out / "last.pt"),
                    "--steps", "5", "--batch", "16", "--eval-every", "5", "--eval-batches", "1",
                    "--valid-ratio", "0.2", "--aux"])
        assert load(d / "run_aux2" / "last.pt")[0].aux_head is not None
        print("順位と収支も予測する学習（--aux）: OK")

        # 収支を分類型（HL-Gauss）で学ぶ: 答えの分布は合計1で、平均が元の値に戻る（丸め・切り捨てなし）
        import torch
        from training.model import HL_MAX, hl_gauss_centers, hl_gauss_target
        y = torch.tensor([-12.3, -0.77, 0.0, 0.39, 4.8, 29.0])
        t = hl_gauss_target(y)
        assert torch.allclose(t.sum(1), torch.ones(len(y)), atol=1e-5)
        assert torch.allclose((t * hl_gauss_centers()).sum(1), y, atol=1e-3), (t * hl_gauss_centers()).sum(1)
        try:
            hl_gauss_target(torch.tensor([HL_MAX + 1.0]))
            raise AssertionError("範囲の外の収支を黙って丸めた")
        except ValueError:
            pass
        hl = d / "run_hl"
        train.main(["--data", str(d / "games4p"), "--out", str(hl), "--preset", "tiny", "--steps", "20",
                    "--batch", "32", "--eval-every", "10", "--eval-batches", "3", "--valid-ratio", "0.2",
                    "--learn-from", "all", "--aux", "--aux-loss", "hlgauss"])
        rec = json.loads((hl / "log.jsonl").read_text().splitlines()[-1])
        assert rec["valid_delta_mae"] >= 0, rec
        m, ck = load(hl / "best.pt")
        assert m.aux_loss == "hlgauss" and ck["aux_loss"] == "hlgauss"
        try:
            train.main(["--data", str(d / "games4p"), "--out", str(d / "run_hl2"), "--init", str(aux / "last.pt"),
                        "--steps", "1", "--aux", "--aux-loss", "hlgauss"])
            raise AssertionError("回帰で学んだ頭を HL-Gauss で続けられてしまった")
        except SystemExit:
            pass
        print("収支を分類型（HL-Gauss）で学ぶ: OK")

        res = d / "eval.json"
        evaluate.main(["--candidate", str(out / "best.pt"), "--opponent", "random", "--games", "2", "--out", str(res)])
        r = json.loads(res.read_text())
        assert r["games"] == 2 and 1 <= r["mean_rank"] <= 4
        print("ランダム相手の対局: OK")

        evaluate.main(["--candidate", str(out / "best.pt"), "--opponent", "rule", "--games", "1"])
        evaluate.main(["--candidate", str(out / "best.pt"), "--opponent", str(out / "last.pt"), "--games", "1"])
        evaluate.main(["--candidate", str(aux / "best.pt"), "--opponent", str(out / "best.pt"), "--games", "1"])
        print("ルールの相手・旧版のモデル相手の対局: OK")

        # compare_aux のまとめ（data ワークフロー）が、同じ形のフォルダから表を作れる
        import shutil
        from compare_report import report
        cmp = d / "cmp"
        for v, run in (("base", out), ("aux", aux)):
            shutil.copytree(run, cmp / "runs" / v)
            evaluate.main(["--candidate", str(run / "best.pt"), "--opponent", "rule", "--games", "1",
                           "--out", str(cmp / "runs" / v / "eval-rule.json")])
        evaluate.main(["--candidate", str(aux / "best.pt"), "--opponent", str(out / "best.pt"), "--games", "1",
                       "--out", str(cmp / "aux-vs-base.json")])
        evaluate.main(["--candidate", str(out / "best.pt"), "--opponent", str(aux / "best.pt"), "--games", "1",
                       "--out", str(cmp / "base-vs-aux.json")])
        text = report(cmp)
        assert "収支は回帰（aux）" in text and "直接対決を合わせた差" in text, text
        print("足す前と後の比べ方のまとめ: OK")

        if with_pxr:
            evaluate.main(["--candidate", str(out / "best.pt"), "--opponent", "pxr", "--games", "1"])
            print("pxr 相手の対局: OK")
    print("すべて OK")


if __name__ == "__main__":
    main()
