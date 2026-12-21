"""偏りを見張る仕組み: 外の決まった相手だけで測る評価、いちばん良い版の記録、下がったときの巻き戻し。

- 評価の相手は「いまの自分」や「過去の自分」を使わず、決まった外の相手（ルールのボット、牌譜モデル、旧版のモデル）だけにします。
  自分とだけ打って強くなったように見えても、外の相手に勝てていなければ意味がないからです。
- 配牌を揃えた対局（duplicate）: 同じ種（seed）の対局を、候補の席を 0→1→2→3 と回して4回打ちます。
  配牌とツモの運が4つの席で揃うので、少ない局数でも比べやすくなります。種は毎回同じものを使うので、版どうしの比較も揃います。
- 平均順位の誤差は、4回1組（1配牌）を1つの単位として出します。
"""

import math


def eval_specs(cand, opp, deals, base_seed):
    specs = []
    for d in range(deals):
        for seat in range(4):
            specs.append((base_seed + d, [cand if s == seat else opp for s in range(4)]))
    return specs


def summarize(rank_rows):
    """rank_rows: 配牌ごとの候補の順位 [[r0, r1, r2, r3], ...]。平均順位と誤差（配牌単位）を返す。"""
    per_deal = [sum(r) / len(r) for r in rank_rows]
    n = len(per_deal)
    mean = sum(per_deal) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in per_deal) / max(n - 1, 1) / n) if n > 1 else float("nan")
    counts = {str(k): sum(r.count(k) for r in rank_rows) for k in range(1, 5)}
    return {"mean_rank": mean, "se": se, "deals": n, "games": n * 4, "rank_counts": counts}


def evaluate(cand, opponents, deals, base_seed, parallel, ruleset, run_games, check_legal=True):
    """opponents: {名前: プレイヤー}。名前ごとの結果と、全体の平均（相手ごとの平均順位の平均）を返す。"""
    out = {}
    for name, opp in opponents.items():
        if opp is cand:   # 自分と同じ相手なら、配牌を揃えると必ず 2.50 になる
            out[name] = {"mean_rank": 2.5, "se": 0.0, "deals": deals, "games": 0, "rank_counts": {}, "mean_score": None}
            continue
        specs = eval_specs(cand, opp, deals, base_seed)
        res = run_games(specs, parallel, ruleset, check_legal=check_legal)
        rows, scores = [], []
        for d in range(deals):
            rows.append([res[d * 4 + seat]["ranks"][seat] for seat in range(4)])
            scores += [res[d * 4 + seat]["scores"][seat] for seat in range(4)]
        out[name] = summarize(rows)
        out[name]["mean_score"] = sum(scores) / len(scores)   # 候補の平均の最終持ち点（順位点の計算用）
    return out, combine(out)


def combine(per_opp):
    """相手ごとの平均順位の平均。誤差が出せない相手（配牌 1 つだけ）が混ざれば、誤差は nan。"""
    vals = list(per_opp.values())
    k = len(vals)
    mean = sum(v["mean_rank"] for v in vals) / k
    ses = [v["se"] for v in vals]
    se = float("nan") if any(math.isnan(s) for s in ses) else math.sqrt(sum(s * s for s in ses)) / k
    return {"mean_rank": mean, "se": se}


def judge(cand, base, z):
    """牌譜モデル（出発点）と比べた判定。平均順位は小さいほど良い。

    better: 誤差の z 倍より大きく良い / same: 誤差の範囲で同じか良い / warn: 誤差の範囲で悪い / bad: 誤差の z 倍より大きく悪い
    誤差が出せないとき（評価の配牌が 1 つだけ）は、良い・悪いと言い切らず same か warn にします。
    """
    diff = cand["mean_rank"] - base["mean_rank"]
    if math.isnan(cand["se"]) or math.isnan(base["se"]):
        return ("warn" if diff > 0 else "same"), diff
    se = math.sqrt(cand["se"] ** 2 + base["se"] ** 2) or 1e-9
    if diff < -z * se:
        return "better", diff
    if diff > z * se:
        return "bad", diff
    return ("warn" if diff > 0 else "same"), diff


class Guard:
    """いちばん良い版の記録と、悪い評価が続いたときの巻き戻しの判断。状態は state.json に残します。"""

    def __init__(self, z=2.0, rollback_after=2, state=None):
        self.z, self.rollback_after = z, rollback_after
        st = state or {}
        self.baseline = st.get("baseline")
        self.best = st.get("best")
        self.bad_streak = st.get("bad_streak", 0)
        self.flagged = st.get("flagged", [])
        self.history = st.get("history", [])

    def state(self):
        return {"baseline": self.baseline, "best": self.best, "bad_streak": self.bad_streak,
                "flagged": self.flagged, "history": self.history[-200:]}

    def set_baseline(self, path, per_opp, combined):
        self.baseline = {"path": str(path), "per_opponent": per_opp, "combined": combined}
        if self.best is None:
            self.best = {"path": str(path), "iteration": 0, "combined": combined, "is_imitation": True}

    def observe(self, iteration, path, per_opp, combined):
        """評価の結果を受け取り、{status, diff, new_best, rollback} を返す。"""
        status, diff = judge(combined, self.baseline["combined"], self.z)
        new_best = combined["mean_rank"] < self.best["combined"]["mean_rank"] and status != "bad"
        if new_best:
            self.best = {"path": str(path), "iteration": iteration, "combined": combined, "is_imitation": False}
        if status == "bad":
            self.bad_streak += 1
            self.flagged.append(str(path))
        else:
            self.bad_streak = 0
        rollback = self.bad_streak >= self.rollback_after
        if rollback:
            self.bad_streak = 0
        rec = {"iteration": iteration, "path": str(path), "per_opponent": per_opp, "combined": combined,
               "status": status, "diff_vs_imitation": diff, "new_best": new_best, "rollback": rollback}
        self.history.append(rec)
        return rec
