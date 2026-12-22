"""相手をまとめて計算する仕組みと CUDA グラフ（selfplay/stacked.py）の試験（ネット接続なし、数分）。

  python tests/test_stacked.py

CPU で確かめること:
  1. まとめた計算（bmm）の出力が、版ごとの PolicyNet の出力と同じ（判断 1・7・70。70 は16ずつに分ける所を通る）。
  2. まとめた相手のプレイヤーが、卓と席ごとに覚えた版で、版ごとの ModelPlayer と同じ手を選ぶ（最善手で比べる）。
     1回ごとに覚えた版が消える。
  3. 過去の自分の置き場は、古い版から順に上書きされ、置き場の重みは保存した版と同じ。
  4. batched_opponents=true でも、同じ種・別のプロセスで2回回すと log.jsonl が（時間を除いて）同じ。
GPU があれば、さらに:
  5. CUDA グラフの再生の出力が、そのままの計算と同じ（学習する自分の形とまとめた相手、判断の数いろいろ。上限を超えたら
     そのまま計算する所も通る）。
"""
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from selfplay.env import make_env  # noqa: E402
from selfplay.players import ModelPlayer, PolicyAdapter, rule_player  # noqa: E402
from selfplay.stacked import GraphRunner, SnapshotSlots, StackedOpponentPlayer, StackedPolicy  # noqa: E402
from training.model import ACTIONS, IN_CHANNELS, PRESETS, TILES, PolicyNet, load, save  # noqa: E402

sys.path.insert(0, str(ROOT / "tests"))
from test_selfplay import normalized_log  # noqa: E402


def make_models(preset, n, aux=False, device="cpu"):
    out = []
    for i in range(n):
        torch.manual_seed(100 + i)
        out.append(PolicyNet(**PRESETS[preset], aux=aux).to(device).eval())
    return out


def random_batch(k, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(k, IN_CHANNELS, TILES, generator=g)
    m = torch.rand(k, ACTIONS, generator=g) < 0.3
    m[:, 0] = True
    m[:, 1] = True     # 合法手は2つ以上
    return x.to(device), m.to(device)


def compare(a, b, m, tol):
    a, b = a.float(), b.float()
    assert torch.allclose(a[m], b[m], rtol=tol, atol=tol), (a[m] - b[m]).abs().max().item()
    assert torch.equal(a[~m], b[~m]), "合法でない手の値が違います"
    top2 = b.masked_fill(~m, -float("inf")).topk(2, dim=1).values
    clear = (top2[:, 0] - top2[:, 1]) > 10 * tol
    assert torch.equal(a.argmax(1)[clear], b.argmax(1)[clear]), "いちばん点の高い手が違います"


def test_stacked_matches_models(device="cpu", tol=1e-4):
    for preset, aux in (("tiny", False), ("small", True)):
        models = make_models(preset, 3, aux, device)
        st = StackedPolicy(models[0], 4, device)
        for i, mdl in enumerate(models):
            st.set_slot(i + 1, mdl)
        for k in (1, 7, 70):
            x, m = random_batch(k, device, seed=k)
            ver = torch.tensor([1 + (j % 3) for j in range(k)], device=device)
            with torch.no_grad():
                a = st.forward(x, m, ver)
                b = torch.cat([models[int(v) - 1](x[j:j + 1], m[j:j + 1]) for j, v in enumerate(ver.tolist())])
            compare(a, b, m, tol)
    print(f"まとめた計算（bmm）の出力が、版ごとのモデルと同じ（{device}）: OK")


def collect_items(n, seed=0):
    """ルールの打ち手で打ちながら、(対局, 席, 局面) を集める（合法手が1つだけの局面も含む）。"""
    rng = random.Random(seed)
    rp = rule_player()
    items, gid = [], 0
    while len(items) < n:
        env = make_env(500 + gid)
        obs = env.reset()
        while not env.done() and len(items) < n:
            for s, o in sorted(obs.items()):
                if rng.random() < 0.5:
                    items.append((gid, s, o))
            obs = env.step({s: a for (s, _), a in zip(sorted(obs.items()),
                                                      rp.act_batch([(0, s, o) for s, o in sorted(obs.items())]))})
        gid += 1
    return items


def test_player_matches_modelplayer():
    adapter = PolicyAdapter("training.model")
    models = make_models("tiny", 3)
    st = StackedPolicy(models[0], 4, "cpu")
    for i, mdl in enumerate(models):
        st.set_slot(i + 1, mdl)
    sp = StackedOpponentPlayer("opponents", st, adapter, "cpu", greedy=True)
    per = [ModelPlayer(f"v{i}", mdl, adapter, "cpu", greedy=True) for i, mdl in enumerate(models)]
    items = collect_items(60)
    rng = random.Random(3)
    slot_of = {}
    for gid, seat, _ in items:
        slot_of.setdefault((gid, seat), rng.randrange(1, 4))
    for (gid, seat), slot in slot_of.items():
        sp.assign(gid, seat, slot)
    got = sp.act_batch(items)
    want = [per[slot_of[(g, s)] - 1].act_batch([(g, s, o)])[0] for g, s, o in items]
    assert [a.encode() for a in got] == [a.encode() for a in want], "卓と席ごとの版で選んだ手が違います"
    assert sp.decisions > 0 and sp.fallbacks == 0
    sp.reset()
    assert not sp.version_of and sp.decisions == 0
    print(f"まとめた相手のプレイヤーが、版ごとの ModelPlayer と同じ手を選ぶ（{len(items)} 局面）: OK")


def test_snapshot_slots():
    adapter = PolicyAdapter("training.model")
    models = make_models("tiny", 5)
    st = StackedPolicy(models[0], 4, "cpu")
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, mdl in enumerate(models):
            p = Path(d) / f"it_{i:05d}.pt"
            save(p, mdl, i)
            paths.append(str(p))
        slots = SnapshotSlots(st, adapter, "cpu", first_slot=1, window=3)
        for p in paths:
            slots.add(p)
        assert all(p not in slots.slot_of_path for p in paths[:2]), "古い版が置き場に残っています"
        assert sorted(slots.slot(p) for p in paths[2:]) == [1, 2, 3]
        assert slots.add(paths[-1]) == slots.slot(paths[-1])   # 同じ版をもう一度足しても置き場は変わらない
        x, m = random_batch(5, seed=9)
        for p in paths[2:]:
            mdl, _ = load(p, "cpu")
            ver = torch.full((5,), slots.slot(p), dtype=torch.long)
            with torch.no_grad():
                compare(st.forward(x, m, ver), mdl(x, m), m, 1e-4)
    print("過去の自分の置き場（古い版から上書き、重みは保存した版と同じ）: OK")


def test_same_seed_same_log_batched():
    """batched_opponents=true で、同じ種・別のプロセスで2回回すと log.jsonl が同じ。過去の自分の置き場も通る。"""
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        torch.manual_seed(0)
        init = d / "imitation.pt"
        save(init, PolicyNet(**PRESETS["tiny"]), 0)
        outs = []
        for name in ("a", "b"):
            out = d / name
            cmd = [sys.executable, "-m", "selfplay.train", "--config", str(ROOT / "selfplay/configs/tiny_cpu.json"),
                   "--init", str(init), "--out", str(out), "--set", "iterations=3", "--set", "games_per_iter=8",
                   "--set", "parallel_games=8", "--set", "save_every=1", "--set", "eval_deals=1",
                   "--set", "eval_parallel=4", "--set", "seed=7", "--set", "batched_opponents=true",
                   "--set", 'opponent_mix={"self": 0.4, "snapshot": 0.4, "imitation": 0.2}']
            subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            outs.append(normalized_log(out))
        a, b = outs
        assert len(a) == len(b) and len(a) >= 6, (len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            assert x == y, f"{i} 行目が違います:\n{x[:400]}\n{y[:400]}"
        its = [json.loads(x) for x in a if '"type": "iteration"' in x]
        assert all("stacked_decisions" in r for r in its)
        assert sum(r["stacked_snapshot_decisions"] for r in its) > 0, "過去の自分の置き場を通っていません"
        assert all(r["fallbacks"] == 0 for r in its)
    print(f"まとめた相手でも、同じ種なら別のプロセスで log.jsonl が同じ（{len(a)} 行）: OK")


def test_cuda_graphs():
    dev = "cuda"
    # 学習する自分の形（方策＋価値のネット）
    from selfplay.learner import VALUE_PRESETS, ValueNet
    pol = make_models("small", 1, device=dev)[0]
    value = ValueNet(IN_CHANNELS, **VALUE_PRESETS["small"]).to(dev).eval()
    runner = GraphRunner(lambda x, m: (pol(x, m).float(), value(x).float()), max_n=16, label="自分")
    with torch.no_grad():
        for k in (1, 7, 16, 20, 7):
            x, m = random_batch(k, dev, seed=k)
            lg, v = runner(x, m)
            compare(lg, pol(x, m), m, 1e-4)
            assert torch.allclose(v, value(x).float(), rtol=1e-4, atol=1e-4)
    assert runner.failed is None and sorted(runner.graphs) == [1, 7, 16], (runner.failed, sorted(runner.graphs))
    # 重みをその場で書き換えても、記録し直さずに新しい重みで計算する
    with torch.no_grad():
        for p in pol.parameters():
            p.mul_(1.01)
        x, m = random_batch(7, dev, seed=7)
        compare(runner(x, m)[0], pol(x, m), m, 1e-4)
    # まとめた相手
    models = make_models("small", 3, device=dev)
    st = StackedPolicy(models[0], 4, dev)
    for i, mdl in enumerate(models):
        st.set_slot(i + 1, mdl)
    gr = GraphRunner(lambda x, m, v: (st.forward(x, m, v),), max_n=8, label="相手")
    with torch.no_grad():
        for k in (1, 7, 8, 12, 7):
            x, m = random_batch(k, dev, seed=10 + k)
            ver = torch.tensor([1 + (j % 3) for j in range(k)], device=dev)
            compare(gr(x, m, ver)[0], st.forward(x, m, ver), m, 1e-4)
        st.set_slot(2, models[0])   # 置き場の上書きも、記録し直さずに効く
        x, m = random_batch(7, dev, seed=3)
        ver = torch.full((7,), 2, dtype=torch.long, device=dev)
        compare(gr(x, m, ver)[0], models[0](x, m), m, 1e-2)   # 畳み込み（TF32）と bmm の違いの分
    assert gr.failed is None and sorted(gr.graphs) == [1, 7, 8], (gr.failed, sorted(gr.graphs))
    # 走り出しに大きい順に全部を記録しても、出力は同じ。記録の置き場はいちばん大きい記録の分を大きく超えない
    # 本番と同じ大きさ（gpu）のモデルで、塊の大きさが置き場の目盛りに埋もれないようにする
    big = make_models("gpu", 2, device=dev)
    st = StackedPolicy(big[0], 3, dev)
    for i, mdl in enumerate(big):
        st.set_slot(i + 1, mdl)
    pw = GraphRunner(lambda x, m, v: (st.forward(x, m, v),), max_n=8, label="相手（先に記録）")
    torch.cuda.synchronize()
    before = torch.cuda.memory_reserved()
    pw.prewarm(lambda n: (torch.zeros(n, IN_CHANNELS, TILES, device=dev),
                          torch.ones(n, ACTIONS, dtype=torch.bool, device=dev),
                          torch.zeros(n, dtype=torch.long, device=dev)))
    grown = torch.cuda.memory_reserved() - before
    assert pw.failed is None and sorted(pw.graphs) == list(range(1, 9)), (pw.failed, sorted(pw.graphs))
    with torch.no_grad():
        for k in (8, 3, 1, 6):
            x, m = random_batch(k, dev, seed=20 + k)
            ver = torch.tensor([1 + (j % 2) for j in range(k)], device=dev)
            compare(pw(x, m, ver)[0], st.forward(x, m, ver), m, 1e-4)
    one = st.size * 4 * 8   # 8判断ぶんの重みの写し
    # 大きい順なら「8判断の記録1つ＋準備の計算の取り置き」でおよそ2つ分。初めて出た順（小さい順）なら 1〜8 の合計で4.5つ分
    assert grown < 3.5 * one, f"記録の置き場が大きすぎます（{grown / 2**20:.0f} MiB、8判断の写しは {one / 2**20:.0f} MiB）"
    print(f"CUDA グラフの再生が、そのままの計算と同じ（自分の形・まとめた相手・重みの書き換え・先に記録、"
          f"先に記録した置き場 {grown / 2**20:.0f} MiB）: OK")


def main():
    test_stacked_matches_models()
    test_player_matches_modelplayer()
    test_snapshot_slots()
    test_same_seed_same_log_batched()
    if torch.cuda.is_available():
        test_stacked_matches_models("cuda", tol=1e-2)   # GPU の畳み込みは TF32 を使うので、bmm と少し違う
        test_cuda_graphs()
    else:
        print("GPU が無いので、CUDA の試験は飛ばします")
    print("すべて OK")


if __name__ == "__main__":
    main()
