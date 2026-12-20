"""pxr を使わずに強さを測るための、簡単なルールで打つ相手。

  tsumogiri  引いた牌をそのまま切る。鳴き・立直・和了もしない（いちばん弱い基準）
  rule       和了できれば和了、立直できれば立直、打牌は向聴数がいちばん小さくなる牌（同じなら字牌・端の牌から）。鳴かない

どちらも RiichiEnv の合法手からしか選ばないので、反則になりません。
"""

from riichienv import ActionType, calculate_shanten

HONOR_FROM = 27
TERMINALS = {0, 8, 9, 17, 18, 26}


def _first(actions, kind):
    return next((a for a in actions if a.action_type == kind), None)


class TsumogiriPlayer:
    def new_game(self):
        pass

    def act(self, obs):
        acts = obs.legal_actions()
        if obs.drawn_tile is not None:
            for a in acts:
                if a.action_type == ActionType.DISCARD and a.tile == obs.drawn_tile:
                    return a
        return _first(acts, ActionType.PASS) or _first(acts, ActionType.DISCARD) or acts[0]


class RulePlayer:
    def new_game(self):
        pass

    def act(self, obs):
        acts = obs.legal_actions()
        for kind in (ActionType.TSUMO, ActionType.RON, ActionType.RIICHI):
            a = _first(acts, kind)
            if a is not None:
                return a
        discards = [a for a in acts if a.action_type == ActionType.DISCARD]
        if discards:
            hand = list(obs.hand)

            def score(a):
                rest = list(hand)
                if a.tile in rest:
                    rest.remove(a.tile)
                kind = a.tile // 4
                outside = 0 if kind >= HONOR_FROM else 1 if kind in TERMINALS else 2
                return (calculate_shanten(rest), outside, a.tile != obs.drawn_tile)
            return min(discards, key=score)
        return _first(acts, ActionType.PASS) or acts[0]
