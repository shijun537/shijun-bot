"""自己対戦の終局の報酬（selfplay/reward.py）の計算を確かめる。torch も riichienv も要りません。

  python tests/test_reward.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from selfplay.reward import check_reward, final_reward, mean_placement_points, placement_points  # noqa: E402

BASE = {"reward_mode": "uma_oka", "rank_reward": [1.0, 0.3333, -0.3333, -1.0], "uma": [20, 10, -10, -20],
        "start_points": 25000, "return_points": 30000, "placement_scale": 0.02}


def expect_exit(cfg, word):
    try:
        check_reward(cfg)
    except SystemExit as e:
        assert word in str(e), e
        return
    raise AssertionError(f"止まりませんでした: {word}")


def test_reward():
    # 順位だけ（これまでどおり）
    rank = dict(BASE, reward_mode="rank")
    assert [final_reward(r, 99999, rank) for r in (1, 2, 3, 4)] == rank["rank_reward"]
    check_reward(rank)

    # 順位点: オカ 20、4人の合計は 0
    scores = [45000, 30000, 18000, 7000]
    pts = [placement_points(r, s, BASE) for r, s in zip((1, 2, 3, 4), scores)]
    assert pts == [15 + 20 + 20, 0 + 10, -12 - 10, -23 - 20], pts
    assert abs(sum(pts)) < 1e-9
    assert abs(final_reward(1, 45000, BASE) - 55 * 0.02) < 1e-12

    # オカなし（返し点 = 配給原点）でも合計 0
    no_oka = dict(BASE, return_points=25000)
    assert abs(sum(placement_points(r, s, no_oka) for r, s in zip((1, 2, 3, 4), scores))) < 1e-9

    # 評価の内訳から出す平均順位点 = 1半荘ずつ足した平均
    games = [(1, 45000), (2, 30000), (4, 7000), (1, 38000)]
    counts = {str(k): sum(r == k for r, _ in games) for k in range(1, 5)}
    mean_score = sum(s for _, s in games) / len(games)
    direct = sum(placement_points(r, s, BASE) for r, s in games) / len(games)
    assert abs(mean_placement_points(counts, mean_score, len(games), BASE) - direct) < 1e-9
    assert mean_placement_points({}, None, 0, BASE) is None

    # 設定が足りなければ止まる
    expect_exit(dict(BASE, uma=None), "ウマ")
    expect_exit(dict(BASE, uma=[20, 10, -10, -10]), "合計")
    expect_exit(dict(BASE, return_points=None), "返し点")
    expect_exit(dict(BASE, reward_mode="points"), "reward_mode")
    assert "オカ +20" in check_reward(BASE)
    print("報酬の計算（順位・順位点・評価の平均順位点・設定の確かめ）: OK")


if __name__ == "__main__":
    test_reward()
