"""学習したモデルを、今のボット（pxr-mahjong）などと手元で打ち比べる。

  python -m training.evaluate --candidate runs/v1/best.pt --opponent pxr --games 40
  python -m training.evaluate --candidate runs/v1/best.pt --opponent random --games 4      # pxr なしの動作確認
  python -m training.evaluate --candidate pxr --opponent random --games 4

候補1人と相手3人で、天鳳ルール（4人・東南戦・赤あり）の対局を RiichiEnv で打たせます。
候補の席は対局ごとに 0→1→2→3 と回します。最後に候補の平均順位・順位の分布・平均の最終持ち点と、
平均順位の標準誤差を出します。平均順位の差を見分けるには数百局が必要です。

プレイヤーの指定:
  pxr            pxr-mahjong の公開の重み（今の shijun-bot と同じ）
  pxr:<名前>     pxr-mahjong の別の重み（例 pxr:pxr_7M_v1.0）
  random         合法手からランダム（動作確認用）
  tsumogiri      引いた牌をそのまま切るだけ（いちばん弱い基準）
  rule           向聴数を減らす牌を切り、立直と和了だけする簡単なルール（pxr なしの基準）
  miai:<ボット>  Miai 麻雀（mikiri）。miai:<ボット>@<重み> で重みも指定（training/miai_player.py）
  <パス>.pt      このリポジトリの学習で作ったチェックポイント（旧版との打ち比べに使う）

pxr を使わずに伸びを測るときは、rule と、ひとつ前の版の .pt を相手にします（docs/TRAINING.md）。
"""

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class RandomPlayer:
    def __init__(self, seed=0):
        self.rnd = random.Random(seed)

    def new_game(self):
        pass

    def act(self, obs):
        return self.rnd.choice(obs.legal_actions())


class PxrPlayer:
    """pxr は1卓に1つ。その卓で受け持つ席の判断を、すべて順番に渡す。"""

    def __init__(self, weights=None, device="cpu"):
        import pxr_mahjong as pxr
        self.p = pxr.load(weights, device=device)

    def new_game(self):
        self.p.end_game(0)

    def act(self, obs):
        return self.p.act(obs)


def make_player(spec, device, seed):
    if spec == "random":
        return RandomPlayer(seed)
    if spec in ("tsumogiri", "rule"):
        from training.baselines import RulePlayer, TsumogiriPlayer
        return RulePlayer() if spec == "rule" else TsumogiriPlayer()
    if spec == "pxr" or spec.startswith("pxr:"):
        return PxrPlayer(spec[4:] or None, device)
    if spec.startswith("miai:"):
        from training.miai_player import make_miai_player
        return make_miai_player(spec)
    from training.model import ModelAgent
    return ModelAgent(spec, device)


def play_game(players, seed):
    """players: 席ごとのプレイヤー（同じものが複数の席を受け持ってよい）。最終の持ち点と順位を返す。"""
    from riichienv import GameRule, RiichiEnv
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), seed=seed)
    for p in {id(p): p for p in players}.values():
        p.new_game()
    obs = env.reset()
    while not env.done():
        obs = env.step({s: players[s].act(o) for s, o in sorted(obs.items())})   # 席の番号順（selfplay/env.py と同じ理由）
    return env.scores(), env.ranks()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--opponent", default="pxr")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, help="結果を JSON で保存する")
    args = ap.parse_args(argv)

    cand = make_player(args.candidate, args.device, args.seed)
    opp = make_player(args.opponent, args.device, args.seed + 1)
    ranks, scores, t0 = [], [], time.time()
    for g in range(args.games):
        seat = g % 4
        players = [cand if s == seat else opp for s in range(4)]
        sc, rk = play_game(players, args.seed + g)
        ranks.append(int(rk[seat]))
        scores.append(int(sc[seat]))
        print(f"対局 {g + 1}/{args.games}: 候補は席 {seat}、{rk[seat]} 位、{sc[seat]} 点")

    n = len(ranks)
    mean = sum(ranks) / n
    se = math.sqrt(sum((r - mean) ** 2 for r in ranks) / max(n - 1, 1) / n)
    dist = Counter(ranks)
    result = {"candidate": args.candidate, "opponent": args.opponent, "games": n, "mean_rank": mean,
              "mean_rank_se": se, "rank_counts": {str(r): dist[r] for r in range(1, 5)},
              "mean_score": sum(scores) / n, "seconds": round(time.time() - t0, 1)}
    print(json.dumps(result, ensure_ascii=False))
    print(f"候補の平均順位 {mean:.2f} ± {se:.2f}（2.50 なら相手と互角）")
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
