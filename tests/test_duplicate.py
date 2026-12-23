"""同じ牌山で席を回す打ち比べ（training/duplicate.py）のテスト。CPU だけで1分ほど、ネット接続なし。

  python tests/test_duplicate.py

pxr は使いません（riichienv と numpy だけ）。torch が入っていれば、モデル（.pt）の打ち手の試験もします。
"""
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training import duplicate as dup  # noqa: E402
from training.baselines import RulePlayer, TsumogiriPlayer  # noqa: E402


def test_arrangements():
    assert dup.arrangements("1v3") == [(0,), (1,), (2,), (3,)]
    arr = dup.arrangements("2v2")
    assert len(arr) == 6
    # 2v2: A の席の組の集まりと、B の席の組（残りの2席）の集まりが同じ → 席・味方の並び・上家の有利が両方に同じだけ
    comp = [tuple(s for s in range(4) if s not in a) for a in arr]
    assert sorted(comp) == sorted(arr)
    assert [sum(s in a for a in arr) for s in range(4)] == [3, 3, 3, 3]
    print("席割り: OK")


def test_check_units():
    units = [[{"a_seats": list(a)} for a in dup.arrangements("2v2")] for _ in range(2)]
    dup.check_units(units, "2v2")
    for bad in (units[0][:5], units[0][1:] + units[0][:1], units[0][:5] + units[0][:1]):
        try:
            dup.check_units([units[1], bad], "2v2", [7, 8])
            raise AssertionError("席割りの欠けや並びのずれで止まらなかった")
        except ValueError as e:
            assert "牌山 8" in str(e)
    print("席割りのそろいの検査: OK")


def test_stats():
    """t の区間、分散の上限、要る牌山の数。"""
    for df, want in ((1, 12.7062), (39, 2.0227), (76, 1.9917)):
        assert abs(dup.t_quantile(0.975, df) - want) < 1e-3, df
    assert abs(dup.chi2_var_factor(39) - 1.24) < 0.005
    rnd = random.Random(0)
    xs = [rnd.gauss(0, 9) for _ in range(40)]
    vu = dup.var_upper(xs, 6)
    assert vu == dup.var_upper(xs, 6)                    # 種を固定しているので毎回同じ
    assert vu["use"] == max(vu["chi2"], vu["bootstrap"]) and vu["chi2"] > vu["var"]
    assert dup.plan_seeds(526.4 * 1.24, 3, 6)["seeds_needed"] == 95
    assert dup.plan_seeds(100, 3, 6)["seeds_needed"] == 40  # 少なくとも40牌山
    print("t の区間・分散の上限・牌山の数: OK")


def test_same_walls():
    """打ち方が違っても、同じシードなら n 番目の局のドラ表示牌が同じ（席を回す評価の前提）。"""
    for seed in (3, 7, 11):
        logs = [dup.play_logged(ps, seed)[2] for ps in ([RulePlayer()] * 4, [TsumogiriPlayer()] * 4)]
        doras = [[e["dora_marker"] for e in log if e["type"] == "start_kyoku"] for log in logs]
        n = min(map(len, doras))
        assert n >= 4 and doras[0][:n] == doras[1][:n], doras
    print("同じシードで同じ牌山: OK")


def test_luck():
    assert dup.tile_kind("5mr") == 4 and dup.tile_kind("9s") == 26 and dup.tile_kind("C") == 33
    assert dup.shanten([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]) == 0
    for seed in range(5):
        _, _, log = dup.play_logged([RulePlayer(), TsumogiriPlayer(), RulePlayer(), TsumogiriPlayer()], seed)
        luck = dup.luck_from_log(log)  # 副露・槓を含めて手牌を最後まで再現できること
        assert abs(sum(luck["haipai"])) < 1e-9
        assert all(abs(x) < 60 for x in luck["draw"])
    print("運の見積もり: OK")


def test_corrected():
    rnd = random.Random(0)
    cs = [[rnd.gauss(0, 1), rnd.gauss(0, 1)] for _ in range(200)]
    ys = [1.0 + 2 * c[0] - 0.5 * c[1] + rnd.gauss(0, 0.3) for c in cs]
    out, beta = dup.corrected(ys, cs)
    assert abs(beta[0] - 2) < 0.2 and abs(beta[1] + 0.5) < 0.2, beta
    assert dup._var(out) < dup._var(ys) / 10 and abs(dup._mean(out) - 1.0) < 0.1
    print("運の補正の係数: OK")


def test_cli():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "dup.json"
        dup.main(["--a", "rule", "--b", "tsumogiri", "--seeds", "8", "--quiet", "--out", str(out)])
        r = json.loads(out.read_text())
        assert r["games"] == 32 and r["rank_diff"]["duplicate"]["mean"] < 0 and r["a_mean_rank"] < 2.5
        r = dup.main(["--a", "rule:0.1", "--b", "rule", "--mode", "2v2", "--seeds", "6", "--quiet"])
        assert r["games"] == 36 and r["score_diff"]["luck_coef"] is None  # 牌山が少ないと補正しない
        assert r["score_diff"]["duplicate_luck"] == r["score_diff"]["duplicate"]
    print("打ち比べのコマンド: OK")


def test_parallel_and_merge():
    """並べて打っても（--jobs）、分けて打って合わせても（--keep-games・--merge）、1本ずつ打ったのと同じ結果。"""
    import time

    def same(x, y):
        x, y = dict(x), dict(y)
        for k in ("seconds", "merged_from", "units"):
            x.pop(k, None)
            y.pop(k, None)
        return json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)

    common = ["--a", "rule:0.1", "--b", "rule", "--mode", "2v2", "--quiet"]
    t0 = time.time()
    seq = dup.main(common + ["--seeds", "8", "--keep-games"])
    t_seq = time.time() - t0
    t0 = time.time()
    par = dup.main(common + ["--seeds", "8", "--jobs", "4"])
    t_par = time.time() - t0
    assert same(seq, par), "並べて打った結果が1本ずつと違う"
    with tempfile.TemporaryDirectory() as d:
        p1, p2, out = Path(d) / "p1.json", Path(d) / "p2.json", Path(d) / "all.json"
        dup.main(common + ["--seeds", "5", "--keep-games", "--out", str(p2), "--seed", "1003", "--jobs", "2"])
        dup.main(common + ["--seeds", "3", "--keep-games", "--out", str(p1)])
        merged = dup.main(["--merge", str(p2), str(p1), "--out", str(out)])
        assert same(seq, merged), "合わせた結果が1本ずつと違う"
        assert [u["seed"] for u in seq["units"]] == list(range(1000, 1008))
        try:
            dup.main(["--merge", str(p1), str(p1)])
            raise AssertionError("同じ牌山を2回合わせられてしまった")
        except ValueError:
            pass
    print(f"並べて打つ・分けて合わせる: OK（1本ずつ {t_seq:.1f} 秒、4プロセス {t_par:.1f} 秒）")


def test_swap():
    """A と B を入れ替えて同じ牌山を打つと、牌山ごとの差がちょうど符号だけ逆になる（席の回しがそろっていることの試験）。"""
    common = ["--mode", "2v2", "--seeds", "4", "--quiet", "--keep-games", "--ruleset", "tenhou"]
    r1 = dup.main(["--a", "rule", "--b", "tsumogiri"] + common)
    r2 = dup.main(["--a", "tsumogiri", "--b", "rule"] + common)
    for u1, u2 in zip(r1["units"], r2["units"]):
        for key in ("rank_diff", "score_diff"):
            m1 = sum(g[key] for g in u1["games"]) / 6
            m2 = sum(g[key] for g in u2["games"]) / 6
            assert abs(m1 + m2) < 1e-9, (u1["seed"], key, m1, m2)
    print("入れ替えると符号だけ逆: OK")


def test_save_logs():
    """--save-logs で全半荘の牌譜が残り、読み直すと同じ運の量になる。残さないときと結果は同じ。"""
    common = ["--a", "rule", "--b", "tsumogiri", "--mode", "2v2", "--seeds", "2", "--quiet", "--keep-games"]
    with tempfile.TemporaryDirectory() as d:
        logs = Path(d) / "logs"
        r = dup.main(common + ["--save-logs", str(logs), "--jobs", "2"])
        plain = dup.main(common)
        files = sorted(p.name for p in logs.iterdir())
        assert len(files) == 12 and files[0] == "seed001000_a01.jsonl.gz", files
        for u, pu in zip(r["units"], plain["units"]):
            for g, pg in zip(u["games"], pu["games"]):
                log = dup.read_log(logs / g.pop("log"))
                assert sum(e["type"] == "start_kyoku" for e in log) >= 1
                luck = dup.luck_from_log(log)
                b = [s for s in range(4) if s not in g["a_seats"]]
                want = sum(luck["draw"][s] for s in g["a_seats"]) / 2 - sum(luck["draw"][s] for s in b) / 2
                assert abs(want - g["luck_draw"]) < 1e-9
                assert g == pg
    print("牌譜の保存: OK")


def test_model_fallbacks():
    """モデル（.pt）が合法手に当たらなかった回数を数え、打ち比べの fallbacks に出す。torch が無ければ飛ばす。"""
    try:
        import torch  # noqa: F401
    except ImportError:
        print("モデルの打ち手: torch が無いので飛ばします")
        return
    from training.model import PRESETS, ModelAgent, PolicyNet, save

    class NoMatch:
        """find_action だけ「当たらない」と返す観測（ほかは本物に任せる）。"""
        def __init__(self, obs):
            self._obs = obs

        def find_action(self, i):
            return None

        def __getattr__(self, k):
            return getattr(self._obs, k)

    with tempfile.TemporaryDirectory() as d:
        pt = Path(d) / "tiny.pt"
        torch.manual_seed(0)
        save(pt, PolicyNet(**PRESETS["tiny"]), 0)
        agent = ModelAgent(str(pt))
        from riichienv import RiichiEnv
        env = RiichiEnv(game_mode="4p-red-half", rule=dup.make_rule(), seed=1)
        obs = env.reset()
        s, o = sorted(obs.items())[0]
        a = agent.act(NoMatch(o))
        assert agent.fallbacks == 1 and a is not None
        r = dup.main(["--a", str(pt), "--b", "rule", "--mode", "2v2", "--seeds", "1", "--quiet"])
        assert r["fallbacks"] == {f"model:{pt}": 0} and r["errors"] == {f"model:{pt}": 0}, r.get("fallbacks")
    print("モデルの打ち手の数え: OK")


if __name__ == "__main__":
    test_arrangements()
    test_check_units()
    test_stats()
    test_same_walls()
    test_luck()
    test_corrected()
    test_cli()
    test_parallel_and_merge()
    test_swap()
    test_save_logs()
    test_model_fallbacks()
    print("すべて OK")
