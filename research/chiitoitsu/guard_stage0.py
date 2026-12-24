"""R2 の決まりの層の段0（と段1 の riichienv の部分）。PC で数分。学習もモデルも使わない。

  python research/chiitoitsu/guard_stage0.py --games 4 --out runs/chiitoitsu/guard-stage0.json

1. riichienv に和了の点数（役・翻・符）を出す関数がありそうか、名前を書き出す（読むのは人。中身は段0 の報告で見る）。
2. 赤5の牌の番号（136の番号）を確かめる: 打牌の手の番号と、続く dahai のイベントの牌の名前（5mr など）を突き合わせる。
   guard.py の RED_IDS（16, 52, 88）と同じかを見る。
3. 立直の手に牌がついているか（宣言牌を一緒に選ぶ形か、次の判断で打牌を選ぶ形か）を見る。
4. 簡単なルールのプレイヤー（training.baselines.RulePlayer）を決まりの層で包み、ホロじゃんに近いルールで数半荘を打つ。
   反則やエラーなく終わるか、点数の突き合わせ（和了・流局のイベントの scores − deltas と、積み上げた点数）が合うかを見る。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class Spy:
    """包んだプレイヤーの手と、そのあとのイベントを覚えて、赤5の番号と立直の形を調べる。"""

    def __init__(self, inner):
        self.inner = inner
        self.last = {}
        self.red_ids = Counter()
        self.plain5_ids = Counter()
        self.riichi_with_tile = Counter()

    def new_game(self, *a):
        self.inner.new_game(*a)

    def act(self, obs):
        import json as _j
        seat = obs.player_id
        evs = [e if isinstance(e, dict) else _j.loads(e) for e in obs.new_events()]
        prev = self.last.pop(seat, None)
        if prev is not None:
            for e in evs:
                if e.get("type") == "dahai" and e.get("actor") == seat:
                    pai = e.get("pai", "")
                    if pai.startswith("5") and len(pai) >= 2:
                        (self.red_ids if pai.endswith("r") else self.plain5_ids)[int(prev)] += 1
                    break
        for a in obs.legal_actions():
            if "RIICHI" in str(a.action_type).upper():
                self.riichi_with_tile[getattr(a, "tile", None) is not None] += 1
        act = self.inner.act(obs)
        if "DISCARD" in str(act.action_type).upper():
            self.last[seat] = act.tile
        return act


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--ruleset", default="holojan")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import riichienv
    from riichienv import RiichiEnv
    from research.chiitoitsu.guard import RED_IDS, GuardedAgent
    from training.baselines import RulePlayer
    from training.duplicate import make_rule
    names = [n for n in dir(riichienv) if any(w in n.lower() for w in ("score", "agari", "yaku", "hora", "win", "han"))]
    guard = GuardedAgent(RulePlayer())
    spy = Spy(guard)
    res = {"riichienv": getattr(riichienv, "__version__", "?"), "score_like_names": names}
    done = 0
    errors = []
    for g in range(args.games):
        env = RiichiEnv(game_mode="4p-red-half", rule=make_rule(args.ruleset), seed=1000 + g)
        spy.new_game()
        obs = env.reset()
        try:
            while not env.done():
                obs = env.step({s: spy.act(o) for s, o in sorted(obs.items())})
            done += 1
        except Exception as ex:     # noqa: BLE001
            errors.append(f"{type(ex).__name__}: {ex}")
    res.update({"games_done": done, "errors": errors[:5],
                "red_ids_seen": sorted(spy.red_ids), "plain5_ids_seen_sample": sorted(spy.plain5_ids)[:12],
                "red_ids_match_guard": sorted(spy.red_ids) == sorted(RED_IDS) if spy.red_ids else None,
                "riichi_action_has_tile": dict((str(k), v) for k, v in spy.riichi_with_tile.items()),
                "guard_fired": guard.fired, "guard_not_found": guard.not_found,
                "score_checked": guard.score_checked, "score_mismatch": guard.score_mismatch})
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
