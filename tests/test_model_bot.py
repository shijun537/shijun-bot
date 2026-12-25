"""自前のモデルで打つボット（bot.py --model）の試験。重みは同じ形の乱数で作る（本物の重みは要らない）。

1. 打ち比べと同じ手を選ぶか: 同じ局面を、打ち比べのプレイヤー（ModelPlayer）と、
   base64 を通したボットの窓口（ModelAgent.decide）に見せ、手が全部同じかを比べる。
2. 起動時の確かめ: 形・読み戻し・1手の時間が出るか。
3. 形が合わないとき: その実行ではモデルを使わず（fatal）、ツモ切りに切り替わるか。
4. 端から端まで: 模擬サーバー（tests/mock_server.py）と bot.py --model を実際につなぎ、
   反則0・候補に無い返事0・ツモ切りへの切り替え0 を確かめる。壊れた observation を混ぜた回も、反則0。

  python tests/test_model_bot.py
"""
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from riichienv import GameRule, RiichiEnv  # noqa: E402
from riichienv.agents import RandomAgent  # noqa: E402

from training import model as tm  # noqa: E402

FAILED = []


def check(ok, what):
    print(("OK   " if ok else "NG   ") + what)
    if not ok:
        FAILED.append(what)


def make_checkpoint(path, seed=0):
    """自己対戦のチェックポイントと同じ形式（selfplay の meta つき）で、乱数の重みを保存する。"""
    torch.manual_seed(seed)
    net = tm.PolicyNet()
    tm.save(path, net, 1000, {"selfplay": {"iteration": 1000, "init": "dummy", "ruleset": "holojan",
                                           "policy_module": "training.model"}})


def to_mjai(action, obs):
    ev = action.to_mjai()
    ev = dict(json.loads(ev) if isinstance(ev, str) else ev)
    ev.setdefault("actor", obs.player_id)
    if ev.get("type") == "dahai":
        ev["tsumogiri"] = obs.drawn_tile is not None and action.tile == obs.drawn_tile
    return ev


def test_same_as_duplicate(ck):
    from model_agent import ModelAgent
    from selfplay.players import ModelPlayer, PolicyAdapter

    agent = ModelAgent(ck)
    adapter = PolicyAdapter("training.model")
    model, _ = adapter.load(str(ck), "cpu")
    ref = ModelPlayer("ref", model, adapter, "cpu", greedy=True)
    compared = same = 0
    for g in range(2):
        seat = g % 4
        env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), seed=700 + g)
        others = RandomAgent()
        agent.new_game()
        obs = env.reset()
        while not env.done():
            acts = {}
            for s, o in obs.items():
                if s != seat:
                    acts[s] = others.act(o)
                    continue
                want = ref.act_batch([(0, s, o)])[0]
                got = agent.decide(o.serialize_to_base64())
                compared += 1
                same += got == to_mjai(want, o)
                acts[s] = want
            obs = env.step(acts)
        agent.end_game()
    check(compared > 100 and same == compared, f"打ち比べと同じ手: {same}/{compared}")
    return agent


def test_self_check(agent):
    r = agent.self_check()
    check(r["decisions"] > 0 and r["max_sec"] is not None, f"起動時の確かめ: {r}")


def test_shape_mismatch(ck):
    from model_agent import ModelAgent
    from pxr_agent import PxrResting

    agent = ModelAgent(ck)
    agent.in_shape = 999   # わざと合わない形にする
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), seed=1)
    o = next(iter(env.reset().values()))
    agent.new_game()
    try:
        agent.decide(o.serialize_to_base64())
        raised = False
    except PxrResting:
        raised = True
    check(raised and agent.fatal, "形が合わないとき: その手はツモ切り、fatal が立つ")
    agent.new_game()
    try:
        agent.decide(o.serialize_to_base64())
        still = False
    except PxrResting:
        still = True
    check(still, "形が合わないとき: 次の対局でもモデルを使わない")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_listening(port, limit=60.0):
    """模擬サーバーが待ち受けを始めるまで待つ（Windows では riichienv の読み込みに時間がかかる）。"""
    end = time.monotonic() + limit
    while time.monotonic() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("模擬サーバーが待ち受けを始めませんでした")


def run_e2e(ck, games, extra_server=(), label=""):
    port = free_port()
    env = dict(os.environ, PYTHONUTF8="1", RIICHILAB_TOKEN="dummy")
    with tempfile.TemporaryDirectory() as d:
        server = subprocess.Popen([sys.executable, str(ROOT / "tests" / "mock_server.py"), "--games", str(games),
                                   "--port", str(port), "--random-seat", *extra_server],
                                  stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env)
        wait_listening(port)
        bot = subprocess.run([sys.executable, str(ROOT / "bot.py"), "--model", str(ck), "--ranked",
                              "--games", str(games), "--url", f"ws://127.0.0.1:{port}"],
                             cwd=d, capture_output=True, text=True, encoding="utf-8", env=env, timeout=900)
        _, err = server.communicate(timeout=120)
    summary = [ln for ln in err.splitlines() if ln.startswith("集計:")]
    stats = json.loads(summary[-1].split(":", 1)[1]) if summary else {}
    log = bot.stdout + bot.stderr
    fallbacks = [int(m) for m in re.findall(r"ツモ切りに切り替え (\d+) 回", log)]
    decided = [int(m) for m in re.findall(r"判断: model (\d+) 回", log)]
    print(f"     {label}: 集計 {json.dumps(stats, ensure_ascii=False)}")
    print(f"     {label}: モデル {decided}、切り替え {fallbacks}")
    for ln in log.splitlines():
        if "起動時の確かめ" in ln or "入力の形" in ln:
            print("     " + ln.split(" ", 2)[-1])
    return server.returncode, bot.returncode, stats, fallbacks, decided


def test_e2e(ck):
    sr, br, stats, fb, dec = run_e2e(ck, 2, label="ふつう")
    check(sr == 0 and br == 0 and stats.get("games") == 2 and stats.get("illegal") == 0
          and stats.get("not_in_possible") == 0, "端から端まで: 2試合、反則0・候補に無い返事0")
    check(len(fb) == 2 and sum(fb) == 0 and sum(dec) > 0, "端から端まで: ツモ切りへの切り替え0")

    sr, br, stats, fb, dec = run_e2e(ck, 1, ("--bad-obs-every", "7"), label="壊れた observation を混ぜる")
    check(sr == 0 and stats.get("illegal") == 0 and stats.get("not_in_possible") == 0 and sum(fb) > 0
          and sum(dec) > 0, "壊れた observation: その手だけツモ切り、反則0、ほかの手はモデル")


def main():
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d) / "dummy_it_01000.pt"
        make_checkpoint(ck)
        agent = test_same_as_duplicate(ck)
        test_self_check(agent)
        test_shape_mismatch(ck)
        test_e2e(ck)
    if FAILED:
        print(f"\n{len(FAILED)} 件の失敗")
        sys.exit(1)
    print("\nすべて OK")


if __name__ == "__main__":
    main()
