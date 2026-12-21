"""自己対戦と評価で卓に座るプレイヤー。

どのプレイヤーも act_batch([(対局番号, 席, Observation), ...]) で手をまとめて返します。
モデルのプレイヤーは合法手の mask を掛けたうえで選ぶので、合法手以外は選びません。
合法手が1つしかない場面では、モデルを使わずにその手を返します（速さのため）。
"""

import importlib

import numpy as np
import torch

from training.baselines import RulePlayer, TsumogiriPlayer


class PolicyAdapter:
    """モデルの種類を差し替えられるようにする窓口。

    module には次の4つを持つ Python のモジュールを指定します（初期値は training.model）:
      features(obs) -> (入力の配列, 合法手の bool 配列)
      load(path, device) -> (モデル, チェックポイントの辞書)
      save(path, model, step, extra)
      モデルは model(x, mask) で行動ごとのロジットを返す nn.Module（合法でない手は大きな負の値）
    """

    def __init__(self, module="training.model"):
        self.name = module
        self.mod = importlib.import_module(module)
        for f in ("features", "load", "save"):
            if not hasattr(self.mod, f):
                raise ValueError(f"{module} に {f}() がありません")

    def features(self, obs):
        return self.mod.features(obs)

    def load(self, path, device):
        return self.mod.load(path, device)

    def save(self, path, model, step, extra=None):
        self.mod.save(path, model, step, extra)


def batch_features(adapter, obs_list):
    xs, ms = zip(*(adapter.features(o) for o in obs_list))
    return np.stack(xs), np.stack(ms)


class ModelPlayer:
    """重みを固定したモデルのプレイヤー。greedy=True ならいちばん点数の高い手（ボットと同じ）、False なら確率で選ぶ。"""

    def __init__(self, name, model, adapter, device="cpu", greedy=True):
        self.name, self.model, self.adapter, self.device, self.greedy = name, model, adapter, device, greedy
        self.model.eval()
        self.fallbacks = 0   # 行動番号が合法手に当たらなかった回数（0 のはず）

    @torch.no_grad()
    def act_batch(self, items):
        out = [None] * len(items)
        todo = []
        for i, (_, _, o) in enumerate(items):
            legal = o.legal_actions()
            if len(legal) == 1:
                out[i] = legal[0]
            else:
                todo.append(i)
        if todo:
            x, m = batch_features(self.adapter, [items[i][2] for i in todo])
            logits = self.model(torch.from_numpy(x).float().to(self.device), torch.from_numpy(m).to(self.device))
            idx = logits.argmax(1) if self.greedy else torch.distributions.Categorical(logits=logits.float()).sample()
            for i, a in zip(todo, idx.tolist()):
                out[i] = pick(items[i][2], int(a), self)
        return out


def pick(obs, idx, owner):
    """行動番号を Action にする。当たらなければ数えたうえで最初の合法手（反則にはしない）。"""
    a = obs.find_action(idx)
    if a is None:
        owner.fallbacks += 1
        a = obs.legal_actions()[0]
    return a


class _Simple:
    """1場面ずつ選ぶルールのプレイヤーを、act_batch の形にする。"""

    def __init__(self, name, player):
        self.name, self.p = name, player

    def act_batch(self, items):
        return [self.p.act(o) for _, _, o in items]


def rule_player():
    return _Simple("rule", RulePlayer())


def tsumogiri_player():
    return _Simple("tsumogiri", TsumogiriPlayer())


def make_fixed_player(spec, adapter, device, imitation_player):
    """評価の相手を名前から作る。rule / tsumogiri / imitation / チェックポイントのパス。"""
    if spec == "rule":
        return rule_player()
    if spec == "tsumogiri":
        return tsumogiri_player()
    if spec == "imitation":
        return imitation_player
    model, _ = adapter.load(spec, device)
    return ModelPlayer(spec, model, adapter, device, greedy=True)
