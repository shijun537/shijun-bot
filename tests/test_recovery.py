"""pxr が途中で失敗したり、判断を飛ばしたりしても、記録から立て直して同じ手を選べるかを確かめる。

同じ対局を、毎回きちんと判断させる pxr（基準）と、わざと失敗・飛ばしを混ぜる pxr（試す側）に
同時に見せ、試す側が失敗の直後の手から基準と同じ手を選ぶかを比べます。

  python tests/test_recovery.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riichienv import GameRule, RiichiEnv  # noqa: E402
from riichienv.agents import RandomAgent  # noqa: E402

from pxr_agent import PxrAgent  # noqa: E402

FAIL_AT = {5, 40, 41, 90}      # この番号の判断でわざとエラー
SKIP_AT = {20, 21, 120}        # この番号の判断は pxr に聞かずに飛ばす


def main():
    ref = PxrAgent(device="cpu")
    test = PxrAgent(device="cpu")
    real = test.player.act_batch

    def flaky(decisions):
        if flaky.fail:
            test.player.seats = test.player._seats()   # 本物のエラーと同じく、pxr が状態を全部捨てる
            raise RuntimeError("わざと起こしたエラー")
        return real(decisions)
    flaky.fail = False
    test.player.act_batch = flaky

    compared = mismatched = 0
    for g in range(2):
        seat = g % 4
        env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), seed=500 + g)
        others = RandomAgent()
        ref.new_game()
        test.new_game()
        obs = env.reset()
        n = 0
        while not env.done():
            acts = {}
            for s, o in obs.items():
                if s != seat:
                    acts[s] = others.act(o)
                    continue
                n += 1
                b64 = o.serialize_to_base64()
                want = ref.decide(b64)
                if n in SKIP_AT:
                    test.skip(b64)
                elif n in FAIL_AT:
                    flaky.fail = True
                    try:
                        test.decide(b64)
                        raise AssertionError("エラーになるはずだった")
                    except RuntimeError:
                        pass
                    flaky.fail = False
                else:
                    got = test.decide(b64)
                    compared += 1
                    if got != want:
                        mismatched += 1
                        print(f"対局{g} 判断{n}: 基準 {want} / 試す側 {got}")
                legal = {la.to_mjai(): la for la in o.legal_actions()}
                acts[s] = legal[o.select_action_from_mjai(want).to_mjai()]
            obs = env.step(acts)
        ref.end_game()
        test.end_game()
        print(f"対局{g}: 判断 {n} 回、順位 {env.ranks()[seat]}")
    print(f"比べた判断 {compared} 回、食い違い {mismatched} 回")
    sys.exit(1 if mismatched else 0)


if __name__ == "__main__":
    main()
