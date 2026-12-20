"""PPO の更新と、牌譜モデルからどれだけ離れたか（偏り）の計測。

損失 = PPO の方策の損失 + kl_coef × KL(いまの自分 ‖ 牌譜モデル) − ent_coef × エントロピー + vf_coef × 価値の誤差

KL の項は「牌譜モデルへの引き寄せ」です。自分とだけ打って変な癖がつくのを抑え、人の打ち方から離れすぎないようにします。
"""

from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F


def _t(a, device, dtype=None):
    t = torch.from_numpy(np.asarray(a)).to(device)
    return t.to(dtype) if dtype is not None else t


def ppo_update(policy, value, imitation, opt, batch, cfg, kl_coef, device, train_policy=True):
    n = len(batch["action"])
    adv = batch["adv"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = Counter()
    count = 0
    policy.train()
    value.train()
    for _ in range(cfg["ppo_epochs"]):
        perm = np.random.permutation(n)
        for s in range(0, n, cfg["minibatch"]):
            j = perm[s:s + cfg["minibatch"]]
            x = _t(batch["x"][j], device, torch.float32)
            m = _t(batch["mask"][j], device)
            a = _t(batch["action"][j], device)
            old_logp = _t(batch["logp"][j], device)
            ad = _t(adv[j], device)
            ret = _t(batch["ret"][j], device)

            v = value(x).float()
            v_loss = F.mse_loss(v, ret)
            loss = cfg["vf_coef"] * v_loss
            if train_policy:
                logp_all = F.log_softmax(policy(x, m).float(), -1)
                logp = logp_all.gather(1, a[:, None]).squeeze(1)
                ratio = torch.exp(logp - old_logp)
                clip = cfg["clip"]
                pg_loss = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                with torch.no_grad():
                    q = F.log_softmax(imitation(x, m).float(), -1)
                p = logp_all.exp()
                kl = (p * (logp_all - q)).sum(-1).mean()
                ent = -(p * logp_all).sum(-1).mean()
                loss = loss + pg_loss + kl_coef * kl - cfg["ent_coef"] * ent
                stats["pg_loss"] += pg_loss.item()
                stats["kl_imitation_train"] += kl.item()
                stats["entropy"] += ent.item()
                stats["clip_frac"] += ((ratio - 1).abs() > clip).float().mean().item()
                stats["approx_kl_old"] += (old_logp - logp).mean().item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(value.parameters()), 1.0)
            opt.step()
            stats["value_loss"] += v_loss.item()
            count += 1
    return {k: v / max(count, 1) for k, v in stats.items()}


@torch.no_grad()
def drift_report(policy, imitation, batch, kind_of_index, device, chunk=1024):
    """いまの自分と牌譜モデルが、同じ場面でどれだけ違う手を選ぶか。

    kl_imitation: KL(いまの自分 ‖ 牌譜モデル) の平均。0 なら同じ、大きいほど離れている
    agreement: いちばん点数の高い手が牌譜モデルと同じだった割合
    kinds_self / kinds_imitation: いちばん点数の高い手の種類（打牌・立直・鳴き・和了・見送りなど）の割合
    """
    policy.eval()
    n = len(batch["action"])
    kl_sum = agree = 0.0
    ks, ki = Counter(), Counter()
    for s in range(0, n, chunk):
        x = _t(batch["x"][s:s + chunk], device, torch.float32)
        m = _t(batch["mask"][s:s + chunk], device)
        lp = F.log_softmax(policy(x, m).float(), -1)
        lq = F.log_softmax(imitation(x, m).float(), -1)
        kl_sum += (lp.exp() * (lp - lq)).sum(-1).sum().item()
        a, b = lp.argmax(1), lq.argmax(1)
        agree += (a == b).sum().item()
        ks.update(kind_of_index.get(int(i), "other") for i in a.tolist())
        ki.update(kind_of_index.get(int(i), "other") for i in b.tolist())
    kinds = sorted(set(ks) | set(ki))
    return {"kl_imitation": kl_sum / max(n, 1), "agreement": agree / max(n, 1),
            "kinds_self": {k: round(ks[k] / n, 4) for k in kinds},
            "kinds_imitation": {k: round(ki[k] / n, 4) for k in kinds}}
