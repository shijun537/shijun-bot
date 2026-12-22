"""学習するプレイヤー（いまの自分）と、その判断の記録。

自分が座った席の判断（合法手が2つ以上ある場面だけ）を、盤面・選んだ手・その確率・局面の見込み（価値）と一緒に残します。
報酬は終局時の順位で決めます（設定の rank_reward。final_reward を渡すと、順位と最終持ち点から
その関数で決めます: selfplay/reward.py の順位点など）。point_reward_scale を 0 より大きくすると、
持ち点の増減もその場で少し報酬に足します（初期値は 0 で使いません）。
"""

from collections import defaultdict

import numpy as np
import torch
from torch import nn

from selfplay.players import batch_features, pick

VALUE_PRESETS = {
    "tiny": {"channels": 16, "blocks": 1, "hidden": 64},
    "small": {"channels": 64, "blocks": 3, "hidden": 256},
}


class ValueNet(nn.Module):
    """局面の見込み（このあと得られる報酬の予想）を出す小さなネット。手を選ぶモデルとは別に持ちます。

    入力の形（チャンネル数 × 34）は手を選ぶモデルと同じ特徴を使うので、モデルを差し替えても動きます。
    """

    def __init__(self, in_channels, tiles=34, channels=64, blocks=3, hidden=256):
        super().__init__()
        self.config = {"in_channels": in_channels, "tiles": tiles, "channels": channels, "blocks": blocks,
                       "hidden": hidden}
        layers = [nn.Conv1d(in_channels, channels, 3, padding=1), nn.SiLU()]
        for _ in range(blocks):
            layers += [nn.Conv1d(channels, channels, 3, padding=1), nn.SiLU()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(channels * tiles, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.head(self.body(x)).squeeze(-1)


def action_kind(action):
    """Action の種類を短い名前にする（偏りの記録用）。"""
    name = str(action.action_type).split(".")[-1].lower()
    return {"tsumo": "agari", "ron": "agari", "daiminkan": "kan", "ankan": "kan", "kakan": "kan"}.get(name, name)


class LearnerPlayer:
    def __init__(self, policy, value, adapter, device, rank_reward, point_reward_scale=0.0, final_reward=None):
        self.policy, self.value, self.adapter, self.device = policy, value, adapter, device
        self.rank_reward, self.point_scale = list(rank_reward), point_reward_scale
        self.final_reward = final_reward    # (順位 1〜4, 最終持ち点) → 報酬。None なら rank_reward
        self.name = "self"
        self.kind_of_index = {}      # 行動番号 → 種類（見たことのある合法手から作る）
        self.runner = None           # CUDA グラフ（selfplay/stacked.py の GraphRunner）。None ならそのまま計算する
        self.reset()

    def reset(self):
        self.fallbacks = 0
        self.rec = {k: [] for k in ("x", "mask", "action", "logp", "value")}
        self.traj = defaultdict(list)       # (対局, 席) → 記録の番号の並び
        self.rewards = {}                   # 記録の番号 → 報酬
        self.finished = []                  # 終わった (対局, 席)
        self.games = 0

    def new_game(self, gid):
        pass

    @torch.no_grad()
    def act_batch(self, items):
        out, todo = [None] * len(items), []
        for i, (_, _, o) in enumerate(items):
            legal = o.legal_actions()
            if len(legal) == 1:
                out[i] = legal[0]
            else:
                todo.append(i)
                for a in legal:
                    self.kind_of_index.setdefault(a.encode(), action_kind(a))
        if not todo:
            return out
        x, m = batch_features(self.adapter, [items[i][2] for i in todo])
        xt, mt = torch.from_numpy(x).float().to(self.device), torch.from_numpy(m).to(self.device)
        self.policy.eval()
        self.value.eval()
        if self.runner is not None:
            logits, v = self.runner(xt, mt)
        else:
            logits, v = self.policy(xt, mt).float(), None
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        logp = dist.log_prob(a)
        if v is None:
            v = self.value(xt).float()
        # GPU から値を判断ごとに受け取ると、そのたびに GPU を待つので、まとめて1回で受け取る（値は同じ）
        a_list, logp_list, v_list = a.tolist(), logp.tolist(), v.tolist()
        for j, i in enumerate(todo):
            gid, seat, o = items[i]
            idx = int(a_list[j])
            out[i] = pick(o, idx, self)
            n = len(self.rec["action"])
            self.rec["x"].append(x[j].astype(np.float16))
            self.rec["mask"].append(m[j])
            self.rec["action"].append(idx)
            self.rec["logp"].append(float(logp_list[j]))
            self.rec["value"].append(float(v_list[j]))
            self.traj[(gid, seat)].append(n)
        return out

    # run_games から呼ばれる
    def on_points(self, gid, seat, delta):
        t = self.traj.get((gid, seat))
        if t and self.point_scale:
            self.rewards[t[-1]] = self.rewards.get(t[-1], 0.0) + delta * self.point_scale

    def on_end(self, gid, ranks, scores, seats):
        """seats: この対局で自分が座っていた席。"""
        self.games += 1
        for s in seats:
            t = self.traj.get((gid, s))
            if t:
                r = (self.final_reward(ranks[s], scores[s]) if self.final_reward
                     else self.rank_reward[ranks[s] - 1])
                self.rewards[t[-1]] = self.rewards.get(t[-1], 0.0) + r
                self.finished.append((gid, s))

    def build_batch(self, gae_lambda):
        """終わった対局の判断から、PPO の学習に使う配列を作る（割引なし、GAE）。"""
        idx, adv, ret = [], [], []
        values = self.rec["value"]
        for key in self.finished:
            t = self.traj[key]
            a_next, v_next = 0.0, 0.0
            advs = [0.0] * len(t)
            for k in range(len(t) - 1, -1, -1):
                n = t[k]
                delta = self.rewards.get(n, 0.0) + v_next - values[n]
                a_next = delta + gae_lambda * a_next
                advs[k], v_next = a_next, values[n]
            idx += t
            adv += advs
            ret += [advs[k] + values[t[k]] for k in range(len(t))]
        if not idx:
            return None
        return {
            "x": np.stack([self.rec["x"][i] for i in idx]),
            "mask": np.stack([self.rec["mask"][i] for i in idx]),
            "action": np.array([self.rec["action"][i] for i in idx], dtype=np.int64),
            "logp": np.array([self.rec["logp"][i] for i in idx], dtype=np.float32),
            "value": np.array([values[i] for i in idx], dtype=np.float32),
            "adv": np.array(adv, dtype=np.float32),
            "ret": np.array(ret, dtype=np.float32),
        }
