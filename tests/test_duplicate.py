"""同じ牌山で席を回す打ち比べ（training/duplicate.py）のテスト。CPU だけで1分ほど、ネット接続なし。

  python tests/test_duplicate.py

pxr と torch は使いません（riichienv と numpy だけ）。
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
    assert len(dup.arrangements("2v2")) == 6
    print("席割り: OK")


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


if __name__ == "__main__":
    test_arrangements()
    test_same_walls()
    test_luck()
    test_corrected()
    test_cli()
    print("すべて OK")
