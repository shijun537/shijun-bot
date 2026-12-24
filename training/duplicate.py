"""2つのボットを、同じ牌山で席を回して打ち比べる（duplicate 形式）。運の分を差し引く補正つき。

  python -m training.duplicate --a runs/v2/best.pt --b runs/v1/best.pt --seeds 100
  python -m training.duplicate --a rule --b tsumogiri --seeds 5                  # pxr なしの動作確認
  python -m training.duplicate --a rule --b rule:0.1 --mode 2v2 --seeds 300 --out dup.json

しくみ:
  1. 同じシードの牌山を、A と B の席割りを変えて何度も打ちます。
     1v3（既定）: A が1人・B が3人。A の席を 0→1→2→3 と回して4半荘。
     2v2      : A が2人・B が2人。席の組み合わせ6通りで6半荘。
     RiichiEnv はシードが同じなら「n 番目の局の牌山」が打ち方によらず同じなので、
     良い配牌や良いツモが A と B の両方に回り、運の差がかなり打ち消されます。
  2. 1半荘ごとに「A の席の平均 − B の席の平均」を順位と素点（最終持ち点）で出し、
     シードごとに平均したものを1標本として、差と 95% 信頼区間を出します。
  3. 残った運を、AIVAT（arXiv 1612.06915）の考え方で差し引きます。牌譜から全員の手牌を再現し、
     偶然で決まる場面ごとに「実際に来たもの − 来るはずだったものの平均」を足し合わせます。
       配牌: その席の配牌の向聴数の良さ − 4人の平均
       ツモ: 引いた牌が向聴数を進めたか（1/0） − まだ見えていない牌から引いたときに進める確率
     どちらも打ち方によらず期待値が0なので、差し引いても平均は偏りません。
     どれだけ差し引くか（係数）はシードを2つに分け、片方で求めた係数をもう片方に使います。

出力の「同じ精度に要る半荘数」は、席を回さず毎回別の牌山で打つ普通の評価を1としたときの比です。
0.25 なら、普通の評価の4分の1の半荘数で同じ幅の信頼区間になります。

プレイヤーの指定は training.evaluate と同じ（pxr, pxr:<名前>, miai:<ボット>, random, tsumogiri, rule, <パス>.pt）に加えて、
  rule:<割合>   rule の打牌を、その割合だけ合法手からランダムに変える（rule との僅差を作る実験用）

ルール（--ruleset）:
  tenhou   天鳳ルール（初期値。今までと同じ）
  holojan  ホロじゃんに近いルール（selfplay/env.py）。順位点（ウマ 5-15・25000点返し、
           selfplay/configs/holojan_rtx4060.json の値）の差も出します。
  # 例: Miai のボット B と、ホロじゃんのウマに合わせたボット J を打ち比べる（docs/HOLOJAN_TRAINING.md）
  python -m training.duplicate --a miai:J --b miai:B --mode 2v2 --seeds 100 --ruleset holojan --out miai_j_vs_b.json

PC で並べて速く打つ（--jobs）と、分けて打って合わせる（--keep-games・--merge）:
  python -m training.duplicate ... --jobs 10                     # 牌山ごとに別のプロセスで打つ。結果は1本ずつ打つのと同じ
  python -m training.duplicate ... --seed 1000 --seeds 50 --keep-games --out part1.json
  python -m training.duplicate ... --seed 1050 --seeds 50 --keep-games --out part2.json
  python -m training.duplicate --merge part1.json part2.json --out all.json   # 1000〜1099 を1回で打ったのと同じ結果
  --keep-games を付けると、半荘ごとの記録（units）も JSON に残します。

本番の測り（holojan/miai-benchmark-protocol.md）で使うもの:
  --save-logs DIR  全半荘の牌譜（mjai、1行1イベント）を DIR に gzip で残す。名前は seed<牌山>_a<A の席>.jsonl.gz
  --delta 3        順位点の差 3 を見分けるのに要る牌山の数を、分散の上限（80%）から出す（試しの集計に使う）
  区間は t 分布の 95% 区間（ci95_t、自由度 = 牌山の数 − 1）も出します。ci95 は今までどおり 1.96 の区間です。
  集計の前に、どの牌山にも全部の席割りが決まった順にちょうど1回ずつあるかを確かめ、無ければ止めます
  （1つでも欠けると、席の有利不利が両方に同じだけ配られなくなるため）。
  モデル（.pt）が合法手に当たらず最初の合法手を打った回数も、Miai と同じく fallbacks に出します（0 のはず）。
"""

import argparse
import gzip
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ---------------------------------------------------------------- 牌と向聴数

_SUITS = {"m": 0, "p": 9, "s": 18}
_HONORS = {"E": 27, "S": 28, "W": 29, "N": 30, "P": 31, "F": 32, "C": 33}


def tile_kind(pai):
    """mjai の牌（'5mr', 'E' など）を 0〜33 の種類に。"""
    if pai in _HONORS:
        return _HONORS[pai]
    return _SUITS[pai[1]] + int(pai[0]) - 1


def shanten(kinds):
    """種類の並びから向聴数（和了形は -1）。副露で減った枚数（13-3n, 14-3n）にも使える。"""
    from riichienv import calculate_shanten
    seen = [0] * 34
    ids = []
    for k in kinds:
        ids.append(k * 4 + seen[k])
        seen[k] += 1
    return calculate_shanten(ids)


# ---------------------------------------------------------------- 運の見積もり（AIVAT 型の制御変数）

def luck_from_log(log):
    """牌譜（mjai の並び）から、席ごとの運の見積もりを返す。

    戻り値: {"haipai": [4席], "draw": [4席]}
      haipai: 各局の「その席の配牌の良さ（−向聴数） − 4人の平均」の合計
      draw  : 各ツモの「向聴数を進めたら1 − 進める牌を引く確率」の合計
    確率は、全員の手牌・捨て牌・副露・ドラ表示牌に出ていない牌から一様に引くとして計算します
    （残りの山と王牌は区別できないので、全体を見た立場ではこれが正しい分布です）。
    """
    haipai = [0.0] * 4
    draw = [0.0] * 4
    hands = [[] for _ in range(4)]
    shown = [0] * 34  # どこかに表に出た（または手牌にある）牌の枚数
    for e in log:
        t = e["type"]
        if t == "start_kyoku":
            shown = [0] * 34
            hands = [[tile_kind(p) for p in h] for h in e["tehais"]]
            for h in hands:
                for k in h:
                    shown[k] += 1
            shown[tile_kind(e["dora_marker"])] += 1
            good = [-shanten(h) for h in hands]
            avg = sum(good) / 4
            for s in range(4):
                haipai[s] += good[s] - avg
        elif t == "tsumo":
            s, k = e["actor"], tile_kind(e["pai"])
            h = hands[s]
            base = shanten(h)
            unseen = [4 - c for c in shown]
            total = sum(unseen)
            useful = [j for j in range(34) if unseen[j] > 0 and shanten(h + [j]) < base]
            p_useful = sum(unseen[j] for j in useful) / total if total else 0.0
            draw[s] += (1.0 if k in useful else 0.0) - p_useful
            h.append(k)
            shown[k] += 1
        elif t == "dahai":
            hands[e["actor"]].remove(tile_kind(e["pai"]))
        elif t in ("chi", "pon", "daiminkan", "ankan"):
            for p in e["consumed"]:
                hands[e["actor"]].remove(tile_kind(p))
        elif t == "kakan":
            hands[e["actor"]].remove(tile_kind(e["pai"]))
        elif t == "dora":
            shown[tile_kind(e["dora_marker"])] += 1
    return {"haipai": haipai, "draw": draw}


LUCK_KEYS = ("haipai", "draw")

# ---------------------------------------------------------------- プレイヤーと対局


class NoisyRulePlayer:
    """rule の打牌を eps の割合だけ合法の打牌からランダムに変える。rule と僅差のボットを作る実験用。"""

    def __init__(self, eps, seed=0):
        from training.baselines import RulePlayer
        self.rule, self.eps, self.rnd = RulePlayer(), eps, random.Random(seed)

    def new_game(self):
        pass

    def reseed(self, seed):
        self.rnd.seed(seed)

    def act(self, obs):
        from riichienv import ActionType
        a = self.rule.act(obs)
        if a.action_type == ActionType.DISCARD and self.rnd.random() < self.eps:
            return self.rnd.choice([x for x in obs.legal_actions() if x.action_type == ActionType.DISCARD])
        return a


def make_player(spec, device="cpu", seed=0):
    if spec.startswith("guard:r2:"):
        # R2 の決まりの層で包む（holojan/r2-guard-plan-20261225.md）。例: guard:r2:runs/hj-sp-R1-s0/checkpoints/it_01000.pt
        from research.chiitoitsu.guard import GuardedAgent
        return GuardedAgent(make_player(spec[len("guard:r2:"):], device, seed), name=spec)
    if spec.startswith("rule:"):
        return NoisyRulePlayer(float(spec[5:]), seed)
    from training.evaluate import make_player as base
    return base(spec, device, seed)


def arrangements(mode):
    """A が座る席の組の一覧。1v3 は4通り、2v2 は6通り。"""
    if mode == "1v3":
        return [(s,) for s in range(4)]
    if mode == "2v2":
        return list(itertools.combinations(range(4), 2))
    raise ValueError(mode)


def make_rule(ruleset="tenhou"):
    from riichienv import GameRule
    if ruleset == "tenhou":
        return GameRule.default_tenhou()
    from selfplay.env import make_rule as sp_rule
    return sp_rule(ruleset)


def holojan_points_config():
    """ホロじゃんの順位点の設定（ウマ・配給原点・返し点）を、自己対戦の設定ファイルから読む。"""
    path = Path(__file__).resolve().parents[1] / "selfplay" / "configs" / "holojan_rtx4060.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return {k: cfg[k] for k in ("uma", "start_points", "return_points")}


def play_logged(players, seed, ruleset="tenhou"):
    """1半荘打って、最終の持ち点・順位・牌譜を返す。"""
    from riichienv import RiichiEnv
    env = RiichiEnv(game_mode="4p-red-half", rule=make_rule(ruleset), seed=seed)
    for p in {id(p): p for p in players}.values():
        p.new_game()
    obs = env.reset()
    while not env.done():
        obs = env.step({s: players[s].act(o) for s, o in sorted(obs.items())})   # 席の番号順（selfplay/env.py と同じ理由）
    return [int(x) for x in env.scores()], [int(x) for x in env.ranks()], env.mjai_log


def game_record(a_seats, scores, ranks, luck, points_cfg=None):
    """1半荘の「A の席の平均 − B の席の平均」。points_cfg があれば順位点の差（points_diff）も足す。"""
    b_seats = [s for s in range(4) if s not in a_seats]

    def diff(xs):
        return sum(xs[s] for s in a_seats) / len(a_seats) - sum(xs[s] for s in b_seats) / len(b_seats)

    rec = {"a_seats": list(a_seats), "scores": scores, "ranks": ranks,
           "rank_diff": diff(ranks), "score_diff": diff(scores),
           "a_mean_rank": sum(ranks[s] for s in a_seats) / len(a_seats)}
    for k in LUCK_KEYS:
        rec["luck_" + k] = diff(luck[k])
    if points_cfg:
        from selfplay.reward import placement_points
        pts = [placement_points(ranks[s], scores[s], points_cfg) for s in range(4)]
        rec["points"] = pts
        rec["points_diff"] = diff(pts)
    return rec


def log_name(seed, a_seats):
    """牌譜のファイル名。例: seed020000_a02.jsonl.gz（牌山 20000、A が席 0 と 2）。"""
    return f"seed{seed:06d}_a{''.join(map(str, a_seats))}.jsonl.gz"


def save_log(log_dir, seed, a_seats, mlog):
    """1半荘の牌譜を mjai の形（1行1イベント）で gzip に書く。戻り値: ファイル名。"""
    name = log_name(seed, a_seats)
    with gzip.open(Path(log_dir) / name, "wt", encoding="utf-8") as f:
        for e in mlog:
            f.write(json.dumps(dict(e), ensure_ascii=False) + "\n")
    return name


def read_log(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def play_unit(a, b, seed, mode="1v3", ruleset="tenhou", points_cfg=None, log_dir=None):
    """1つの牌山で全部の席割りを打つ。戻り値: 半荘の記録の list。log_dir があれば牌譜も残す。"""
    games = []
    for j, a_seats in enumerate(arrangements(mode)):
        for p in (a, b):
            if hasattr(p, "reseed"):
                p.reseed(seed * 100 + j)
        players = [a if s in a_seats else b for s in range(4)]
        scores, ranks, mlog = play_logged(players, seed, ruleset)
        rec = game_record(a_seats, scores, ranks, luck_from_log(mlog), points_cfg)
        if log_dir:
            rec["log"] = save_log(log_dir, seed, a_seats, mlog)
        games.append(rec)
    return games


def _log_unit(log, i, n, seed, games):
    if log:
        d = sum(g["rank_diff"] for g in games) / len(games)
        log(f"牌山 {i + 1}/{n}（シード {seed}）: 順位の差 A−B {d:+.2f}")


def play_duplicate(a, b, seeds, mode="1v3", log=print, ruleset="tenhou", points_cfg=None, log_dir=None):
    """seeds ごとに全部の席割りを打つ。戻り値: シードごとの半荘の記録の並び。"""
    seeds = list(seeds)
    units = []
    for i, seed in enumerate(seeds):
        games = play_unit(a, b, seed, mode, ruleset, points_cfg, log_dir)
        units.append(games)
        _log_unit(log, i, len(seeds), seed, games)
    return units


# ---------------------------------------------------------------- 並べて打つ（--jobs）

_WORKER = {}


def _worker_init():
    """子のプロセスは1つの CPU で動かす（torch や BLAS が CPU を取り合わないように）。"""
    import os
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def _worker_unit(job):
    """子のプロセスで1つの牌山を打つ。プレイヤーはプロセスごとに1回だけ作る（重みの読み込みを繰り返さない）。"""
    a_spec, b_spec, device, base_seed, seed, mode, ruleset, points_cfg, log_dir = job
    key = (a_spec, b_spec, device, base_seed)
    if key not in _WORKER:
        a = make_player(a_spec, device, base_seed)
        b = make_player(b_spec, device, base_seed + 1) if b_spec != a_spec else a
        _WORKER.clear()
        _WORKER[key] = (a, b)
    a, b = _WORKER[key]
    players = {id(p): p for p in (a, b)}.values()
    before = {p.name: (p.fallbacks, p.errors) for p in players if hasattr(p, "errors")}
    games = play_unit(a, b, seed, mode, ruleset, points_cfg, log_dir)
    counts = {p.name: (p.fallbacks - before[p.name][0], p.errors - before[p.name][1])
              for p in players if hasattr(p, "errors")}
    return games, counts


def play_duplicate_parallel(a_spec, b_spec, seeds, jobs, mode="1v3", log=print, ruleset="tenhou",
                            points_cfg=None, device="cpu", base_seed=1000, log_dir=None):
    """牌山ごとに別のプロセスで打つ。戻り値: (play_duplicate と同じ並び（シードの順）, Miai の {名前: [fallbacks, errors]})。

    どのプレイヤーも、1つの牌山の結果が「その牌山のシード」だけで決まる（reseed を持つか、決まった手を打つ）
    ので、1本ずつ打ったときと同じ結果になります。
    """
    from concurrent.futures import ProcessPoolExecutor
    seeds = list(seeds)
    work = [(a_spec, b_spec, device, base_seed, s, mode, ruleset, points_cfg, log_dir) for s in seeds]
    units, counts = [], {}
    with ProcessPoolExecutor(max_workers=jobs, initializer=_worker_init) as ex:
        for i, (games, cnt) in enumerate(ex.map(_worker_unit, work)):
            units.append(games)
            for name, (f, e) in cnt.items():
                c = counts.setdefault(name, [0, 0])
                c[0] += f
                c[1] += e
            _log_unit(log, i, len(seeds), seeds[i], games)
    return units, counts


def check_units(units, mode, seeds=None):
    """どの牌山にも、全部の席割りが arrangements(mode) の順にちょうど1回ずつあるかを確かめる。無ければ止める。

    1つでも欠けたり並びがずれたりすると、席（親の順）・味方の並び・上家の有利不利が両方に同じだけ配られず、
    summarize も席割りの番号（u[j]）をそろえて読めなくなるため。
    """
    want = [list(x) for x in arrangements(mode)]
    for i, u in enumerate(units):
        got = [list(g["a_seats"]) for g in u]
        if got != want:
            name = seeds[i] if seeds is not None else i
            raise ValueError(f"牌山 {name} の席割りが {got} です（{mode} では {want} の順に1回ずつのはず）。"
                             "この牌山を含む結果は使えません")


def merge_results(parts):
    """--keep-games で残した JSON を合わせる。牌山の重なりは許さず、シードの順に並べ直す。"""
    head = {k: parts[0].get(k) for k in ("a", "b", "mode", "ruleset", "points_config")}
    seen, units = set(), []
    for p in parts:
        if "units" not in p:
            raise ValueError("合わせる JSON には --keep-games で残した units が要ります")
        for k, v in head.items():
            if p.get(k) != v:
                raise ValueError(f"{k} が違う結果は合わせられません（{v!r} と {p.get(k)!r}）")
        for u in p["units"]:
            if u["seed"] in seen:
                raise ValueError(f"牌山 {u['seed']} が2回入っています")
            seen.add(u["seed"])
            units.append(u)
    units.sort(key=lambda u: u["seed"])
    return head, [u["seed"] for u in units], [u["games"] for u in units]


# ---------------------------------------------------------------- 集計


def _mean(xs):
    return sum(xs) / len(xs)


def _var(xs):
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / max(len(xs) - 1, 1)


def _fit(ys, cs):
    """y を制御変数 c（期待値0）で説明する係数。最小二乗（切片あり）。"""
    import numpy as np
    X = np.array(cs, dtype=float)
    y = np.array(ys, dtype=float)
    X = X - X.mean(axis=0)
    y = y - y.mean()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta.tolist()


MIN_SEEDS_FOR_LUCK = 40  # これより少ないと係数がぶれて、かえって幅が広がる


def corrected(ys, cs, min_n=MIN_SEEDS_FOR_LUCK):
    """2分割の交差推定で係数を決め、y − β·c を返す。係数を当てる側のデータで係数を決めないので偏らない。
    標本が min_n より少ないときは補正せず、そのまま返す（係数は None）。"""
    n = len(ys)
    if n < min_n:
        return list(ys), None
    folds = [list(range(0, n, 2)), list(range(1, n, 2))]
    out = list(ys)
    betas = []
    for fit_idx, use_idx in ((folds[0], folds[1]), (folds[1], folds[0])):
        beta = _fit([ys[i] for i in fit_idx], [cs[i] for i in fit_idx])
        betas.append(beta)
        for i in use_idx:
            out[i] = ys[i] - sum(bk * ck for bk, ck in zip(beta, cs[i]))
    return out, [_mean([b[k] for b in betas]) for k in range(len(betas[0]))]


def _betacf(a, b, x):
    """不完全ベータ関数の連分数（Numerical Recipes の betacf）。"""
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1 + aa / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return h


def _betainc(a, b, x):
    """正則化不完全ベータ関数 I_x(a, b)。"""
    if x <= 0 or x >= 1:
        return 0.0 if x <= 0 else 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_quantile(p, df):
    """t 分布の p 分位点（p > 0.5）。scipy を使わずに、累積分布を二分法で解く。"""
    def cdf(t):
        return 1 - 0.5 * _betainc(df / 2, 0.5, df / (df + t * t))
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2


def chi2_var_factor(df, p=0.8):
    """標本の分散を何倍すれば、本当の分散の p 上限（正規分布の前提）になるか。df/χ²_(1−p)(df)。
    χ² の分位点は Wilson–Hilferty の近似。40牌山（df=39）で約 1.24。"""
    z = {0.8: 0.8416212335729143, 0.9: 1.2815515655446004, 0.95: 1.6448536269514722}[p]
    k = df
    q = k * (1 - 2 / (9 * k) - z * math.sqrt(2 / (9 * k))) ** 3
    return k / q


BOOTSTRAP_REPS = 10000


def var_upper(xs, games_per_seed, p=0.8, reps=BOOTSTRAP_REPS, seed=0):
    """牌山ごとの値 xs から、1半荘あたりの分散の p 上限を2つの出し方で出し、大きい方を use にする。
      chi2     : 標本の分散 × df/χ²（正規分布の前提）
      bootstrap: 牌山を選び直して（reps 回、種は固定）分散を出し、その p 分位点（裾の重さに強い）"""
    import numpy as np
    x = np.asarray(xs, dtype=float)
    n = len(x)
    if n < 3:
        return None
    base = float(x.var(ddof=1)) * games_per_seed
    chi2 = base * chi2_var_factor(n - 1, p)
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, n, size=(reps, n))].var(axis=1, ddof=1) * games_per_seed
    b = float(np.quantile(boot, p))
    return {"p": p, "var": base, "chi2": chi2, "bootstrap": b, "use": max(chi2, b)}


Z_POWER = 2.8   # 両側 5% の 1.96 + 検出力 8割の 0.84（holojan/miai-benchmark-protocol.md の 4.）
MIN_SEEDS_PLAN = MIN_SEEDS_FOR_LUCK


def plan_seeds(var_use, delta, games_per_seed):
    """差 delta を 8割の確からしさで見分けるのに要る半荘と牌山の数（牌山は MIN_SEEDS_PLAN 以上）。"""
    games = math.ceil(var_use * (Z_POWER / delta) ** 2)
    seeds = max(MIN_SEEDS_PLAN, math.ceil(games / games_per_seed))
    return {"delta": delta, "var_upper": var_use, "games_needed": games, "seeds_needed": seeds,
            "games": seeds * games_per_seed}


def _interval(xs):
    m = _mean(xs)
    se = math.sqrt(_var(xs) / len(xs))
    q = t_quantile(0.975, len(xs) - 1) if len(xs) > 1 else float("nan")
    return {"mean": m, "se": se, "ci95": [m - 1.96 * se, m + 1.96 * se],
            "t": q, "ci95_t": [m - q * se, m + q * se]}


def summarize(units, keys=LUCK_KEYS):
    """シードごとの記録から、差・信頼区間・分散の比べを出す。"""
    G = len(units[0])
    out = {"seeds": len(units), "games": len(units) * G, "games_per_seed": G}
    targets = ("rank_diff", "score_diff") + (("points_diff",) if "points_diff" in units[0][0] else ())
    for target in targets:
        unit_y = [_mean([g[target] for g in u]) for u in units]
        unit_c = [[_mean([g["luck_" + k] for g in u]) for k in keys] for u in units]
        unit_y_cv, beta = corrected(unit_y, unit_c)

        # 普通の評価（毎回別の牌山）の1半荘あたりの分散: 席割りごとに、シードをまたいだ分散を平均
        single_var = _mean([_var([u[j][target] for u in units]) for j in range(G)])
        single_cv_var = []
        for j in range(G):
            ys = [u[j][target] for u in units]
            cs = [[u[j]["luck_" + k] for k in keys] for u in units]
            single_cv_var.append(_var(corrected(ys, cs)[0]))
        single_cv_var = _mean(single_cv_var)

        dup_var = _var(unit_y) * G          # 1半荘あたりに直した分散
        dup_cv_var = _var(unit_y_cv) * G

        def ratio(v):
            return v / single_var if single_var > 0 else float("nan")

        out[target] = {
            "duplicate": _interval(unit_y),
            "duplicate_luck": _interval(unit_y_cv),
            "luck_coef": dict(zip(keys, beta)) if beta else None,
            "var_per_game": {"independent": single_var, "luck_only": single_cv_var,
                             "duplicate": dup_var, "duplicate_luck": dup_cv_var},
            "var_upper80": var_upper(unit_y_cv, G),
            "games_ratio": {"luck_only": ratio(single_cv_var), "duplicate": ratio(dup_var),
                            "duplicate_luck": ratio(dup_cv_var)},
        }
    out["a_mean_rank"] = _mean([g["a_mean_rank"] for u in units for g in u])
    return out


def report(res):
    lines = []
    for target, name, unit in (("rank_diff", "平均順位の差 A−B（小さいほど A が強い）", ".3f"),
                               ("score_diff", "平均素点の差 A−B（点）", ".0f"),
                               ("points_diff", "平均順位点の差 A−B（大きいほど A が強い）", ".2f")):
        if target not in res:
            continue
        r = res[target]
        lines.append(name)
        for k, label in (("duplicate", "席を回す"), ("duplicate_luck", "席を回す＋運の補正")):
            iv = r[k]
            ci = iv.get("ci95_t", iv["ci95"])
            lines.append(f"  {label}: {iv['mean']:{unit}}  95%区間（t） [{ci[0]:{unit}}, {ci[1]:{unit}}]")
        g = r["games_ratio"]
        if r["luck_coef"] is None:
            lines.append(f"  （牌山が {MIN_SEEDS_FOR_LUCK} 未満なので運の補正はしていません）")
        lines.append(f"  同じ精度に要る半荘数（普通の評価=1）: 運の補正だけ {g['luck_only']:.2f}、"
                     f"席を回す {g['duplicate']:.2f}、両方 {g['duplicate_luck']:.2f}")
        vu = r.get("var_upper80")
        if vu:
            lines.append(f"  1半荘の分散（補正つき） {vu['var']:.1f}、80%上限 {vu['use']:.1f}"
                         f"（χ² {vu['chi2']:.1f}、ブートストラップ {vu['bootstrap']:.1f}）")
    if res.get("plan"):
        pl = res["plan"]
        lines.append(f"差 {pl['delta']} を見分けるのに要る数（分散の上限 {pl['var_upper']:.1f}）: "
                     f"{pl['games_needed']} 半荘 → {pl['seeds_needed']} 牌山（{pl['games']} 半荘）")
    for key, label in (("fallbacks", "合法手に当たらず代わりの手を打った回数"), ("errors", "エラーの回数")):
        if res.get(key):
            lines.append(f"{label}: " + "、".join(f"{k} {v}" for k, v in res[key].items()))
    return "\n".join(lines)


def add_plan(res, delta):
    """--delta のとき、順位点の差の分散の上限から要る牌山の数を足す（holojan のときだけ）。"""
    if delta is None:
        return
    vu = (res.get("points_diff") or {}).get("var_upper80")
    if not vu:
        raise SystemExit("--delta は --ruleset holojan（順位点の差）で牌山が3つ以上のときに使えます")
    res["plan"] = plan_seeds(vu["use"], delta, res["games_per_seed"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", help="比べたいボット（候補）")
    ap.add_argument("--b", help="比べる相手（基準）")
    ap.add_argument("--mode", choices=("1v3", "2v2"), default="1v3")
    ap.add_argument("--seeds", type=int, default=20, help="牌山の数。半荘数は 1v3 で4倍、2v2 で6倍")
    ap.add_argument("--seed", type=int, default=1000, help="最初の牌山のシード")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, help="結果を JSON で保存する")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="並べて打つプロセスの数（牌山ごと）。1 なら今までどおり1本ずつ")
    ap.add_argument("--keep-games", action="store_true", help="半荘ごとの記録（units）も JSON に残す（--merge で使う）")
    ap.add_argument("--merge", nargs="+", type=Path, help="--keep-games で残した JSON を合わせて集計し直す")
    ap.add_argument("--ruleset", choices=("tenhou", "holojan"), default="tenhou")
    ap.add_argument("--require-kiriage", action="store_true",
                    help="holojan のとき、切り上げ満貫の riichienv が入っていなければ止める")
    ap.add_argument("--save-logs", type=Path, help="全半荘の牌譜（mjai）をこのフォルダに gzip で残す")
    ap.add_argument("--delta", type=float, help="この順位点の差を見分けるのに要る牌山の数を出す（試しの集計用）")
    args = ap.parse_args(argv)
    if args.merge:
        return merge_main(args)
    if not (args.a and args.b):
        ap.error("--a と --b を指定してください（--merge のときは要りません）")
    points_cfg = None
    if args.ruleset != "tenhou":
        from selfplay.env import check_ruleset
        print("ルール: " + check_ruleset(args.ruleset, args.require_kiriage))
        points_cfg = holojan_points_config()

    seeds = list(range(args.seed, args.seed + args.seeds))
    log_dir = None
    if args.save_logs:
        args.save_logs.mkdir(parents=True, exist_ok=True)
        log_dir = str(args.save_logs)
    t0 = time.time()
    log = None if args.quiet else print
    counts = {}
    if args.jobs > 1:
        a = b = None
        units, counts = play_duplicate_parallel(args.a, args.b, seeds, args.jobs, args.mode, log, args.ruleset, points_cfg,
                                        args.device, args.seed, log_dir)
    else:
        a = make_player(args.a, args.device, args.seed)
        b = make_player(args.b, args.device, args.seed + 1) if args.b != args.a else a
        units = play_duplicate(a, b, seeds, args.mode, log=log, ruleset=args.ruleset, points_cfg=points_cfg,
                               log_dir=log_dir)
    check_units(units, args.mode, seeds)
    res = {"a": args.a, "b": args.b, "mode": args.mode, **summarize(units),
           "seconds": round(time.time() - t0, 1)}
    if args.ruleset != "tenhou":
        res["ruleset"] = args.ruleset
        res["points_config"] = points_cfg
        res["a_mean_points"] = _mean([sum(g["points"][s] for s in g["a_seats"]) / len(g["a_seats"])
                                      for u in units for g in u])
    for p in {id(p): p for p in (a, b) if p is not None}.values():
        if hasattr(p, "errors"):   # Miai: 合法手に見つからなかった手とエラーの数（どちらも 0 のはず）
            counts[p.name] = [p.fallbacks, p.errors]
    for name, (f, e) in counts.items():
        res.setdefault("fallbacks", {})[name] = f
        res.setdefault("errors", {})[name] = e
    if log_dir:
        res["logs"] = log_dir
    add_plan(res, args.delta)
    if args.keep_games:
        res["units"] = [{"seed": s, "games": g} for s, g in zip(seeds, units)]
    print(json.dumps({k: v for k, v in res.items() if k != "units"}, ensure_ascii=False))
    print(report(res))
    if args.out:
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    return res



def merge_main(args):
    parts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.merge]
    head, seeds, units = merge_results(parts)
    check_units(units, head["mode"], seeds)
    res = {"a": head["a"], "b": head["b"], "mode": head["mode"], **summarize(units),
           "seconds": round(sum(p.get("seconds", 0) for p in parts), 1)}
    if head.get("ruleset"):
        res["ruleset"] = head["ruleset"]
        res["points_config"] = head["points_config"]
        res["a_mean_points"] = _mean([sum(g["points"][s] for s in g["a_seats"]) / len(g["a_seats"])
                                      for u in units for g in u])
    for key in ("fallbacks", "errors"):
        for p in parts:
            for name, n in (p.get(key) or {}).items():
                res.setdefault(key, {})[name] = res.get(key, {}).get(name, 0) + n
    res["merged_from"] = [str(p) for p in args.merge]
    add_plan(res, args.delta)
    if args.keep_games:
        res["units"] = [{"seed": s, "games": g} for s, g in zip(seeds, units)]
    print(json.dumps({k: v for k, v in res.items() if k != "units"}, ensure_ascii=False))
    print(report(res))
    if args.out:
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    return res


if __name__ == "__main__":
    main()
