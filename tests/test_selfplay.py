"""自己対戦の仕組みを CPU で小さく通して確かめる（ネット接続なし、数分）。

  python tests/test_selfplay.py

学習していない小さなモデルを「牌譜モデル」の代わりにして、
「対局を集める → PPO で学ぶ → 保存 → 外の相手と評価 → いちばん良い版の記録 → 巻き戻し → 続きから」が
反則なく最後まで動くことだけを確かめます。強さは確かめません。
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from selfplay import guard as guard_mod  # noqa: E402
from selfplay import train as sp_train  # noqa: E402
from selfplay.env import make_env, run_games  # noqa: E402
from selfplay.players import rule_player, tsumogiri_player  # noqa: E402
from training.model import PRESETS, ModelAgent, PolicyNet, save  # noqa: E402

sys.path.insert(0, str(ROOT / "tests"))
from test_reward import test_reward  # noqa: E402


def deals_in_order(seed, player):
    """1局目・2局目…に配られた牌山（最初のドラ表示牌と配牌）を、局の順に並べる。"""
    env = make_env(seed)
    obs = env.reset()
    out, last = [(tuple(env.dora_indicators), tuple(map(tuple, env.hands)))], (env.round_wind, env.kyoku_idx, env.honba)
    while not env.done():
        obs = env.step({s: a for (s, _), a in zip(obs.items(), player.act_batch([(0, s, o) for s, o in obs.items()]))})
        key = (env.round_wind, env.kyoku_idx, env.honba)
        if key != last:
            out.append(tuple(env.dora_indicators[:1]))
            last = key
    return out


def test_guard_logic():
    g = guard_mod.Guard(z=2.0, rollback_after=2)
    base = {"mean_rank": 2.40, "se": 0.05}
    g.set_baseline("imit.pt", {}, base)
    assert g.best["is_imitation"]
    r = g.observe(1, "a.pt", {}, {"mean_rank": 2.20, "se": 0.05})
    assert r["status"] == "better" and r["new_best"] and not r["rollback"]
    r = g.observe(2, "b.pt", {}, {"mean_rank": 2.60, "se": 0.05})
    assert r["status"] == "bad" and not r["rollback"] and g.best["path"] == "a.pt"
    r = g.observe(3, "c.pt", {}, {"mean_rank": 2.65, "se": 0.05})
    assert r["status"] == "bad" and r["rollback"], r
    assert g.flagged == ["b.pt", "c.pt"]
    r = g.observe(4, "d.pt", {}, {"mean_rank": 2.45, "se": 0.05})
    assert r["status"] == "warn" and not r["new_best"]
    s = guard_mod.summarize([[1, 2, 3, 4], [1, 1, 2, 2]])
    assert abs(s["mean_rank"] - 2.0) < 1e-9 and s["games"] == 8
    print("見張りの判定（良い版・悪い評価・巻き戻し）: OK")


def main():
    test_guard_logic()
    test_reward()

    rp, tp = rule_player(), tsumogiri_player()
    for seed in (5, 6):
        a, b = deals_in_order(seed, rp), deals_in_order(seed, tp)
        assert all(x == y for x, y in zip(a, b)), "打ち方が違うと、同じ種でも牌山が変わっています"
    assert deals_in_order(5, rp)[0] != deals_in_order(6, rp)[0]
    print("同じ種なら、打ち方が違っても n 局目の牌山は同じ: OK")

    res = run_games([(s, [rp] * 4) for s in (1, 2)], parallel=2, ruleset="holojan")
    assert all(sorted(r["ranks"]) == [1, 2, 3, 4] for r in res)
    print("ホロじゃんに近いルールの卓: OK")

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        torch.manual_seed(0)
        init = d / "imitation.pt"
        save(init, PolicyNet(**PRESETS["tiny"]), 0)
        out = d / "sp"
        base_args = ["--config", str(ROOT / "selfplay/configs/tiny_cpu.json"), "--init", str(init),
                     "--out", str(out), "--set", "games_per_iter=2", "--set", "parallel_games=2",
                     "--set", "eval_deals=1", "--set", "eval_parallel=4", "--set", "value_warmup_iters=1",
                     "--set", 'opponent_mix={"self": 0.5, "snapshot": 0.25, "imitation": 0.15, "rule": 0.1}']
        # 評価をわざと「はっきり悪い」にして、巻き戻しまで通す
        real_judge = guard_mod.judge
        guard_mod.judge = lambda cand, base, z: ("bad", 1.0)
        try:
            sp_train.main(base_args + ["--set", "iterations=3", "--set", "rollback_after=2"])
        finally:
            guard_mod.judge = real_judge

        recs = [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
        its = [r for r in recs if r["type"] == "iteration"]
        evals = [r for r in recs if r["type"] == "eval"]
        assert recs[0]["type"] == "baseline" and recs[0]["per_opponent"]["imitation"]["mean_rank"] == 2.5
        assert len(its) == 3 and len(evals) == 3, (len(its), len(evals))
        assert all(r["fallbacks"] == 0 for r in its + evals), "行動番号が合法手に当たらない場面がありました"
        assert not its[0]["train_policy"] and its[1]["train_policy"]
        assert its[1]["decisions"] > 0 and "kl_imitation" in its[1] and "kinds_self" in its[1]
        assert all(e["status"] == "bad" for e in evals) and any(e["rollback"] for e in evals)
        assert (out / "best.pt").exists() and json.loads((out / "best.json").read_text())["is_imitation"]
        ckpts = sorted((out / "checkpoints").glob("it_*.pt"))
        assert len(ckpts) == 3
        print("対局 → 学習 → 保存 → 評価 → 巻き戻し: OK（反則 0）")

        # 保存した版は、今までの評価の道具（ModelAgent）でそのまま読める
        agent = ModelAgent(str(ckpts[-1]))
        env = make_env(7)
        obs = env.reset()
        while not env.done():
            obs = env.step({s: agent.act(o) for s, o in obs.items()})
        print("保存した版で1局: OK")

        sp_train.main(base_args + ["--set", "iterations=4", "--resume"])
        recs = [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [r["iteration"] for r in recs if r["type"] == "iteration"][-1] == 4
        assert sum(r["type"] == "baseline" for r in recs) == 1
        print("続きから: OK")

        # 始めるたびに run-record.json に1件足す（出発点の重みの SHA-256・命令・コードの版）
        import hashlib
        runs = json.loads((out / "run-record.json").read_text(encoding="utf-8"))["runs"]
        assert [r["kind"] for r in runs] == ["selfplay", "selfplay"] and [r["args"]["resume"] for r in runs] == [False, True]
        assert all(r["init"]["sha256"] == hashlib.sha256(init.read_bytes()).hexdigest() for r in runs)
        assert runs[0]["init"]["record"] is None and runs[0]["config"]["iterations"] == 3
        print("自己対戦の記録（run-record.json）: OK")

        # ホロじゃんの設定: 順位点の報酬と、学習しない別のモデル（pool）を卓に混ぜる
        hj = d / "hj"
        sp_train.main(["--config", str(ROOT / "selfplay/configs/holojan_tiny_cpu.json"), "--init", str(init),
                       "--out", str(hj), "--set", "require_kiriage=false", "--set", "uma=[20, 10, -10, -20]",
                       "--set", "return_points=30000", "--set", "iterations=2", "--set", "games_per_iter=2",
                       "--set", "parallel_games=2", "--set", "eval_deals=1", "--set", "eval_parallel=4",
                       "--set", 'opponent_mix={"self": 0.4, "pool": 0.4, "imitation": 0.2}',
                       "--set", f'opponent_pool={json.dumps([str(ckpts[0]), str(ckpts[1])])}'])
        recs = [json.loads(line) for line in (hj / "log.jsonl").read_text(encoding="utf-8").splitlines()]
        its = [r for r in recs if r["type"] == "iteration"]
        evals = [r for r in recs if r["type"] == "eval"]
        assert len(its) == 2 and its[-1]["decisions"] > 0 and all(r["fallbacks"] == 0 for r in its + evals)
        assert recs[0]["per_opponent"]["rule"]["mean_points"] is not None
        assert all(isinstance(e["per_opponent"]["rule"]["mean_score"], float) for e in evals)
        print("ホロじゃんの設定（順位点の報酬・別のモデルを相手に混ぜる）: OK")

        test_same_seed_same_log(d, init)
    print("すべて OK")


TIME_KEYS = ("seconds", "seconds_play", "seconds_total", "games_per_hour")


def normalized_log(out):
    """log.jsonl から時間の項目を除き、出力フォルダの名前をそろえたもの（同じ種の2回を比べるため）。"""
    recs = []
    for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        for k in TIME_KEYS:
            r.pop(k, None)
        recs.append(json.dumps(r, sort_keys=True).replace(json.dumps(str(out))[1:-1], "OUT"))
    return recs


def test_same_seed_same_log(d, init):
    """同じ種・同じ設定で別々のプロセスで2回回すと、log.jsonl が（時間を除いて）同じになる（CPU）。

    riichienv の観測の dict は席の並びがプロセスごとに変わるので、別のプロセスで確かめる。
    """
    import subprocess
    outs = []
    for name in ("same_a", "same_b"):
        out = d / name
        cmd = [sys.executable, "-m", "selfplay.train", "--config", str(ROOT / "selfplay/configs/tiny_cpu.json"),
               "--init", str(init), "--out", str(out), "--set", "iterations=2", "--set", "games_per_iter=4",
               "--set", "parallel_games=4", "--set", "eval_deals=1", "--set", "eval_parallel=4",
               "--set", "seed=7"]
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        outs.append(normalized_log(out))
    a, b = outs
    assert len(a) == len(b) and len(a) >= 4, (len(a), len(b))
    for i, (x, y) in enumerate(zip(a, b)):
        assert x == y, f"{i} 行目が違います:\n{x[:400]}\n{y[:400]}"
    its = [json.loads(x) for x in a if '"type": "iteration"' in x]
    assert its and its[0]["decisions"] > 0
    print(f"同じ種なら、別のプロセスで回しても log.jsonl が同じ（{len(a)} 行）: OK")


if __name__ == "__main__":
    main()
