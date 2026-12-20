"""ホロじゃん設定の確認（ネット接続なし、数秒）。

  python tests/test_holojan.py                    設定と対局を確かめる（公式版でも切り上げ満貫の版でも動く）
  python tests/test_holojan.py --require-kiriage  切り上げ満貫の版が入っていなければ失敗にする
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.holojan import holojan_rule, kiriage_enabled, make_env  # noqa: E402


def test_rule():
    r = holojan_rule()
    assert r.sanchaho_is_draw is False          # トリロンは3人とも和了
    assert r.is_kokushi_musou_13machi_double is False
    assert r.is_suuankou_tanki_double and r.is_junsei_chuurenpoutou_double and r.is_daisuushii_double
    assert r.allows_ron_on_ankan_for_kokushi_musou
    assert r.yakuman_pao_is_liability_only
    assert r.kuikae_forbidden
    print("ルールの設定: OK")


def test_game():
    from riichienv.agents import RandomAgent
    for seed in range(3):
        env = make_env(seed=seed)
        agent, obs = RandomAgent(), env.reset()
        while not env.done():
            obs = env.step({s: agent.act(o) for s, o in obs.items()})
        assert sum(env.scores()) == 100000, env.scores()  # 供託は終局でトップに入る
    print("ホロじゃん設定でランダムに3試合: OK")


def test_score(require_kiriage):
    from riichienv import calculate_score
    ko, oya = (calculate_score(4, 30, o, False, 0, 4).pay_ron for o in (False, True))
    if kiriage_enabled():
        assert (ko, oya) == (8000, 12000), (ko, oya)
        assert calculate_score(3, 60, False, False, 0, 4).pay_ron == 8000
        assert calculate_score(4, 25, False, False, 0, 4).pay_ron == 6400
        print("切り上げ満貫: あり（30符4翻のロンは子 8000点・親 12000点）")
    else:
        assert (ko, oya) == (7700, 11600), (ko, oya)
        print("切り上げ満貫: なし（公式版の riichienv。30符4翻のロンは子 7700点）")
        if require_kiriage:
            sys.exit("切り上げ満貫の版が入っていません（tools/build_riichienv_kiriage.py）")


if __name__ == "__main__":
    test_rule()
    test_game()
    test_score("--require-kiriage" in sys.argv)
    print("すべて OK")
