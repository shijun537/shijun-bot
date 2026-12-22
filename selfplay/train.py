"""自己対戦（PPO）で、牌譜をまねて学んだモデルをさらに鍛える。説明は docs/SELFPLAY.md。

  # CPU で仕組みが最後まで通るかを見る（数分。強さは測れません）
  python -m selfplay.train --config selfplay/configs/tiny_cpu.json --init runs/try/best.pt --out runs/sp-try

  # RTX 4060 で本格的に（Ctrl+C で止めても --resume で続きから）
  python -m selfplay.train --config selfplay/configs/rtx4060.json --init runs/v1/best.pt --out runs/sp1
  python -m selfplay.train --config selfplay/configs/rtx4060.json --init runs/v1/best.pt --out runs/sp1 --resume

  # 設定の一部だけ変える
  python -m selfplay.train ... --set kl_coef=0.5 --set ruleset=holojan

  # ホロじゃん（ルール・切り上げ満貫・ウマ 5-15 の順位点の報酬。docs/HOLOJAN_TRAINING.md）
  python -m selfplay.train --config selfplay/configs/holojan_rtx4060.json --init runs/hj-imit/best.pt --out runs/hj-sp1

出力（--out の中）:
  checkpoints/it_00010.pt …  保存した版すべて（training.evaluate や ModelAgent でそのまま読めます）
  best.pt / best.json         外の相手との評価がいちばん良い版（最初は牌譜モデルそのもの）
  last.pt / state.json        続きから学ぶための最新の状態
  log.jsonl                   1回ごとの記録（学習・偏り・評価）
"""

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selfplay import guard as guard_mod  # noqa: E402
from selfplay.env import check_ruleset, run_games  # noqa: E402
from selfplay.learner import VALUE_PRESETS, LearnerPlayer, ValueNet  # noqa: E402
from selfplay.players import (ModelPlayer, PolicyAdapter, make_fixed_player, rule_player,  # noqa: E402
                              tsumogiri_player)
from selfplay.ppo import drift_report, ppo_update  # noqa: E402
from selfplay.reward import check_reward, final_reward, mean_placement_points  # noqa: E402

DEFAULTS = {
    "policy_module": "training.model",  # モデルの種類（selfplay/players.py の PolicyAdapter）
    "ruleset": "tenhou",                # tenhou（ランク戦）/ holojan
    "require_kiriage": False,           # holojan のとき、切り上げ満貫の riichienv が無ければ止める
    "device": "cpu",
    "seed": 0,
    "iterations": 3,                    # 「対局を集める → 学ぶ」を何回くり返すか
    "games_per_iter": 4,                # 1回に打つ半荘の数
    "parallel_games": 4,                # 同時に進める卓の数（GPU ではまとめて判断するので多いほど速い）
    # 卓の相手の混ぜ方（各席を独立にこの割合で選ぶ。self の席が1つも無ければ1つを self にする）
    # pool は opponent_pool に並べた、学習しない別のモデル（別の日の牌譜で作った牌譜モデルなど）
    "opponent_mix": {"self": 0.5, "snapshot": 0.2, "imitation": 0.2, "rule": 0.1},
    "opponent_pool": [],                # pool の席に座らせるモデルの .pt のパス（席ごとに1つを無作為に選ぶ）
    "opponent_greedy": False,           # 学習中の相手（過去の自分・牌譜モデル）を確率で打たせる（False）か、最善手だけか
    "snapshot_window": 20,              # 過去の自分として使う、最近の保存版の数
    # 報酬（selfplay/reward.py）
    "reward_mode": "rank",              # rank: 順位だけ / uma_oka: 順位点（ウマ・オカ込み）
    "rank_reward": [1.0, 0.3333, -0.3333, -1.0],  # rank のとき。1位〜4位。平均順位を下げるのと同じ向き
    "uma": None,                        # uma_oka のとき。1位〜4位のウマ（1000点を1とする。合計 0）
    "start_points": 25000,              # uma_oka のとき。配給原点（riichienv の対局は 25000 点で始まる）
    "return_points": None,              # uma_oka のとき。返し点（オカ = (返し点 - 配給原点) × 4。オカなしなら配給原点と同じ）
    "placement_scale": 0.02,            # uma_oka のとき。順位点にかける数（順位点 50 で報酬 1）
    "point_reward_scale": 0.0,          # 持ち点の増減 × この値を、その場で報酬に足す（0 で使わない）
    # PPO
    "lr": 3e-5,
    "value_lr": 3e-4,
    "value_preset": "small",
    "value_warmup_iters": 2,            # 最初の何回かは価値のネットだけを学ぶ（手の選び方は変えない）
    "ppo_epochs": 3,
    "minibatch": 512,
    "clip": 0.2,
    "vf_coef": 0.5,
    "ent_coef": 0.01,
    "gae_lambda": 0.95,
    # 牌譜モデルへの引き寄せ（KL）
    "kl_coef": 0.2,
    "kl_target": None,                  # 数値を入れると、KL がその前後に収まるよう kl_coef を自動で上げ下げ
    "kl_coef_min": 0.01,
    "kl_coef_max": 5.0,
    "kl_warn": 0.5,                     # KL がこれを超えたら注意を出す
    # 保存と評価
    "save_every": 1,
    "eval_every": 1,                    # 保存の何回に1回、外の相手と評価するか（保存の回数で数える）
    "eval_deals": 2,                    # 評価の配牌の数（1配牌 = 席を回して4局）
    "eval_opponents": ["rule", "imitation"],  # rule / tsumogiri / imitation / 旧版の .pt のパス
    "eval_parallel": 16,
    "eval_seed": 900000,
    "eval_z": 2.0,                      # 牌譜モデルより「誤差の何倍」悪ければ悪いとみなすか
    "rollback_after": 2,                # 悪い評価が何回続いたら、いちばん良い版に戻すか
    "rollback_kl_boost": 2.0,           # 戻したときに kl_coef を何倍にするか
    "check_legal": True,                # 選んだ手がすべて合法手かを毎回確かめる
    # 再現性（同じ種なら同じ結果）。CPU は既定のままで同じ結果になる（tests/test_selfplay.py で確かめる）。
    # GPU は true にすると、決まった計算の仕方だけを使う（少し遅くなる）。それでも GPU の結果がビット単位で
    # 同じになるかは PC で確かめるまで分からないので、GPU の実行どうしは統計で比べる（holojan/loops.md）。
    "deterministic": False,
    # 速くする仕組み（selfplay/stacked.py。どちらも既定では使わない）
    # batched_opponents: 牌譜モデルの相手と過去の自分を、版が違っても1回の計算にまとめる。相手（版の選び方）と
    #   その手の確率は同じで、確率で手を選ぶときの乱数の引き方と、小数の丸めがわずかに変わる
    # cuda_graphs: GPU のとき、学習する自分とまとめた相手の前向きを、判断の数ごとに CUDA グラフに記録して再生する
    #   （出力は同じ。CPU では使わない）
    "batched_opponents": False,
    "cuda_graphs": False,
}

GRAPH_MAX_SELF = 64        # 学習する自分を CUDA グラフで再生する判断の数の上限（これより多ければそのまま計算）
GRAPH_MAX_OPPONENTS = 16   # まとめた相手の上限（判断ごとに重みを写すので、記録の置き場が判断の数に比例して大きくなる。
                           # 16 で約0.4GB。1周の判断はふつう約7個）


def load_config(path, sets):
    cfg = dict(DEFAULTS)
    if path:
        cfg.update({k: v for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()
                    if not k.startswith("_")})
    for s in sets or []:
        k, _, v = s.partition("=")
        if k not in DEFAULTS:
            sys.exit(f"--set の {k} は設定にありません")
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k] = v
    return cfg


def seat_kinds(rng, mix):
    names = [k for k, w in mix.items() if w > 0]
    kinds = [rng.choices(names, [mix[k] for k in names])[0] for _ in range(4)]
    if "self" not in kinds:
        kinds[rng.randrange(4)] = "self"
    return kinds


class SnapshotPool:
    """過去の自分。保存した版から選び、読み込んだものは少しだけ手元に置いておく。"""

    def __init__(self, adapter, device, greedy, window, keep=4, label="snapshot"):
        self.adapter, self.device, self.greedy, self.window, self.keep = adapter, device, greedy, window, keep
        self.label = label
        self.paths, self.cache = [], {}

    def add(self, path):
        self.paths.append(str(path))

    def pick_path(self, rng, exclude=()):
        """選ぶ版のパスだけを返す（乱数の引き方は pick と同じ）。"""
        cands = [p for p in self.paths[-self.window:] if p not in exclude]
        return rng.choice(cands) if cands else None

    def pick(self, rng, exclude=()):
        p = self.pick_path(rng, exclude)
        if p is None:
            return None
        if p not in self.cache:
            if len(self.cache) >= self.keep:
                self.cache.pop(next(iter(self.cache)))
            model, _ = self.adapter.load(p, self.device)
            self.cache[p] = ModelPlayer(f"{self.label}:{Path(p).name}", model, self.adapter, self.device, self.greedy)
        return self.cache[p]


def save_ckpt(adapter, path, policy, value, iteration, cfg, extra=None):
    meta = {"value": value.state_dict(), "value_config": value.config,
            "selfplay": {"iteration": iteration, "init": cfg["init"], "ruleset": cfg["ruleset"],
                         "policy_module": cfg["policy_module"]}}
    meta.update(extra or {})
    adapter.save(path, policy, iteration, meta)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="selfplay/configs/*.json")
    ap.add_argument("--init", type=Path, required=True, help="出発点にする牌譜モデル（training.train の best.pt）")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true", help="--out の last.pt と state.json から続ける")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="設定を1つ上書き（何度でも）")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    cfg["init"] = str(args.init)
    dev = cfg["device"]
    if dev.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("GPU が見えません。GPU 用の PyTorch を入れたか確かめるか、--set device=\"cpu\" にしてください。")
    rule_desc = check_ruleset(cfg["ruleset"], cfg["require_kiriage"])
    reward_desc = check_reward(cfg)
    if cfg["opponent_mix"].get("pool", 0) > 0 and not cfg["opponent_pool"]:
        sys.exit("opponent_mix に pool があるのに、opponent_pool にモデルが入っていません")
    for p in cfg["opponent_pool"]:
        if not Path(p).exists():
            sys.exit(f"opponent_pool のモデル {p} が見つかりません")
    if cfg["deterministic"]:
        import os
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # CUDA を使い始める前に
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    adapter = PolicyAdapter(cfg["policy_module"])
    imitation, _ = adapter.load(args.init, dev)
    for p in imitation.parameters():
        p.requires_grad_(False)
    imitation.eval()
    policy, _ = adapter.load(args.init, dev)
    value = None

    out = args.out
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    state = {}
    if args.resume:
        if not state_path.exists():
            sys.exit(f"{state_path} がありません。--resume なしで始めてください。")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        policy, _ = adapter.load(out / "last.pt", dev)
        value = ValueNet(**ck["value_config"]).to(dev)
        value.load_state_dict(ck["value"])
    else:
        from selfplay.env import make_env   # 入力の形を知るために1場面だけ作る
        env0 = make_env(0, cfg["ruleset"])
        obs = env0.reset()
        while not obs:
            obs = env0.step({})
        x0, _ = adapter.features(next(iter(obs.values())))
        value = ValueNet(x0.shape[0], x0.shape[1], **VALUE_PRESETS[cfg["value_preset"]]).to(dev)

    opt = torch.optim.Adam([{"params": policy.parameters(), "lr": cfg["lr"]},
                            {"params": value.parameters(), "lr": cfg["value_lr"]}])
    if args.resume and "optimizer" in ck:
        opt.load_state_dict(ck["optimizer"])
    kl_coef = state.get("kl_coef", cfg["kl_coef"])
    start_iter = state.get("iteration", 0)
    saves = state.get("saves", 0)

    reward_fn = None if cfg["reward_mode"] == "rank" else (lambda rank, score: final_reward(rank, score, cfg))
    learner = LearnerPlayer(policy, value, adapter, dev, cfg["rank_reward"], cfg["point_reward_scale"], reward_fn)
    learner.kind_of_index.update({int(k): v for k, v in state.get("kind_of_index", {}).items()})
    imit_greedy = ModelPlayer("imitation", imitation, adapter, dev, greedy=True)
    imit_sampler = ModelPlayer("imitation", imitation, adapter, dev, greedy=cfg["opponent_greedy"])
    rule_p, tsumo_p = rule_player(), tsumogiri_player()
    snapshots = SnapshotPool(adapter, dev, cfg["opponent_greedy"], cfg["snapshot_window"])
    for p in state.get("snapshots", []):
        snapshots.add(p)
    pool = SnapshotPool(adapter, dev, cfg["opponent_greedy"], window=max(len(cfg["opponent_pool"]), 1),
                        keep=max(len(cfg["opponent_pool"]), 1), label="pool")
    for p in cfg["opponent_pool"]:
        pool.add(p)
    stacked_opp, slots = None, None
    if cfg["batched_opponents"]:
        from selfplay.stacked import SnapshotSlots, StackedOpponentPlayer, StackedPolicy
        if StackedPolicy.supports(imitation):
            # 置き場 0 は牌譜モデル、1 から snapshot_window 個は過去の自分
            stacked = StackedPolicy(imitation, 1 + cfg["snapshot_window"], dev)
            stacked.set_slot(0, imitation)
            slots = SnapshotSlots(stacked, adapter, dev, 1, cfg["snapshot_window"])
            for p in snapshots.paths[-cfg["snapshot_window"]:]:
                slots.add(p)
            stacked_opp = StackedOpponentPlayer("opponents", stacked, adapter, dev, cfg["opponent_greedy"])
        else:
            print("注意: このモデルの形ではまとめた計算を使えないので、batched_opponents は使いません")
    if cfg["cuda_graphs"]:
        if dev.startswith("cuda"):
            from selfplay.stacked import GraphRunner
            learner.runner = GraphRunner(lambda x, m: (policy(x, m).float(), value(x).float()), GRAPH_MAX_SELF,
                                         "学習する自分")
            if stacked_opp is not None:
                stacked_opp.runner = GraphRunner(lambda x, m, v: (stacked_opp.stacked.forward(x, m, v),),
                                                 GRAPH_MAX_OPPONENTS, "まとめた相手")
            # 走り出しに、判断の数の大きい順に全部を記録して、記録の置き場が育たないようにする
            from training.model import ACTIONS, IN_CHANNELS, TILES
            t_pw = time.time()

            def dummy(n, with_ver=False):
                x = torch.zeros(n, IN_CHANNELS, TILES, device=dev)
                m = torch.ones(n, ACTIONS, dtype=torch.bool, device=dev)
                return (x, m, torch.zeros(n, dtype=torch.long, device=dev)) if with_ver else (x, m)
            with torch.no_grad():
                learner.policy.eval()
                learner.value.eval()
                learner.runner.prewarm(lambda n: dummy(n))
                if stacked_opp is not None and stacked_opp.runner is not None:
                    stacked_opp.runner.prewarm(lambda n: dummy(n, True))
            torch.cuda.empty_cache()
            print(f"CUDA グラフを記録しました（{time.time() - t_pw:.0f} 秒）")
        else:
            print("注意: cuda_graphs は GPU のときだけ使います（今回は使いません）")
    guard = guard_mod.Guard(cfg["eval_z"], cfg["rollback_after"], state.get("guard"))
    fixed = {spec: make_fixed_player(spec, adapter, dev, imit_greedy) for spec in cfg["eval_opponents"]}

    log = (out / "log.jsonl").open("a", encoding="utf-8")

    def write(rec):
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()

    def run_eval(cand_player):
        per, comb = guard_mod.evaluate(cand_player, fixed, cfg["eval_deals"], cfg["eval_seed"], cfg["eval_parallel"],
                                       cfg["ruleset"], run_games, cfg["check_legal"])
        if cfg["reward_mode"] == "uma_oka":   # 判定は平均順位のまま。順位点は記録と表示だけ
            for v in per.values():
                v["mean_points"] = mean_placement_points(v["rank_counts"], v.get("mean_score"), v["games"], cfg)
        return per, comb

    def fmt(per):
        return ", ".join(f"{k} {v['mean_rank']:.2f}±{v['se']:.2f}"
                         + (f"（順位点 {v['mean_points']:+.1f}）" if v.get("mean_points") is not None else "")
                         for k, v in per.items())

    print(f"ルール: {rule_desc}。報酬: {reward_desc}。出発点: {args.init}。"
          f"モデル {sum(p.numel() for p in policy.parameters()):,} パラメータ、価値のネット "
          f"{sum(p.numel() for p in value.parameters()):,} パラメータ")
    if guard.baseline is None:
        t0 = time.time()
        per, comb = run_eval(imit_greedy)
        guard.set_baseline(args.init, per, comb)
        shutil.copyfile(args.init, out / "best.pt")   # 最初の「いちばん良い版」は牌譜モデルそのもの
        write({"type": "baseline", "per_opponent": per, "combined": comb, "seconds": round(time.time() - t0, 1)})
        print("出発点（牌譜モデル）の評価: " + fmt(per))

    def save_state(iteration):
        save_ckpt(adapter, out / "last.pt", policy, value, iteration, cfg, {"optimizer": opt.state_dict()})
        st = {"iteration": iteration, "saves": saves, "kl_coef": kl_coef, "snapshots": snapshots.paths,
              "guard": guard.state(), "kind_of_index": learner.kind_of_index, "config": cfg}
        state_path.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "best.json").write_text(json.dumps(guard.best, ensure_ascii=False, indent=1), encoding="utf-8")

    for it in range(start_iter + 1, cfg["iterations"] + 1):
        t0 = time.time()
        learner.reset()
        if stacked_opp is not None:
            stacked_opp.reset()
        specs, self_seats = [], []
        for g in range(cfg["games_per_iter"]):
            kinds = seat_kinds(rng, cfg["opponent_mix"])
            if stacked_opp is not None:
                # 版の選び方（乱数の引き方）は下の今の道と同じ。選べる版が無ければ牌譜モデル（置き場 0）
                snap_path = snapshots.pick_path(rng, exclude=set(guard.flagged)) if "snapshot" in kinds else None
                snap_slot = 0 if snap_path is None else slots.slot(snap_path)
                seats = []
                for s, k in enumerate(kinds):
                    if k in ("imitation", "snapshot"):
                        stacked_opp.assign(g, s, 0 if k == "imitation" else snap_slot)
                        seats.append(stacked_opp)
                    elif k == "pool":
                        seats.append(pool.pick(rng) or imit_sampler)
                    else:
                        seats.append({"self": learner, "rule": rule_p, "tsumogiri": tsumo_p}[k])
            else:
                snap = snapshots.pick(rng, exclude=set(guard.flagged)) if "snapshot" in kinds else None
                table = {"self": learner, "imitation": imit_sampler, "rule": rule_p, "tsumogiri": tsumo_p,
                         "snapshot": snap or imit_sampler}
                seats = [(pool.pick(rng) or imit_sampler) if k == "pool" else table[k] for k in kinds]
            specs.append((rng.randrange(1, 2**31 - 1), seats))
            self_seats.append([s for s, k in enumerate(kinds) if k == "self"])
        train_ranks = []

        def on_end(gid, ranks, scores):
            learner.on_end(gid, ranks, scores, self_seats[gid])
            train_ranks.extend(ranks[s] for s in self_seats[gid])

        run_games(specs, cfg["parallel_games"], cfg["ruleset"], on_points=learner.on_points, on_end=on_end,
                  check_legal=cfg["check_legal"])
        t_play = time.time() - t0
        batch = learner.build_batch(cfg["gae_lambda"])
        if (stacked_opp is not None or learner.runner is not None) and dev.startswith("cuda"):
            torch.cuda.empty_cache()   # 対局や評価で取っておかれた塊を返してから、いちばんメモリを使う更新に入る
        train_policy = it > cfg["value_warmup_iters"]
        upd = ppo_update(policy, value, imitation, opt, batch, cfg, kl_coef, dev, train_policy) if batch else {}
        drift = drift_report(policy, imitation, batch, learner.kind_of_index, dev) if batch else {}

        warn = []
        if drift and cfg["kl_target"]:
            if drift["kl_imitation"] > 1.5 * cfg["kl_target"]:
                kl_coef = min(kl_coef * 1.5, cfg["kl_coef_max"])
            elif drift["kl_imitation"] < cfg["kl_target"] / 1.5:
                kl_coef = max(kl_coef / 1.5, cfg["kl_coef_min"])
        if drift and drift["kl_imitation"] > cfg["kl_warn"]:
            warn.append(f"牌譜モデルから大きく離れています（KL {drift['kl_imitation']:.3f}）")
        fallbacks = learner.fallbacks + imit_sampler.fallbacks + imit_greedy.fallbacks
        if stacked_opp is not None:
            fallbacks += stacked_opp.fallbacks
        rec = {"type": "iteration", "iteration": it, "games": len(specs), "decisions": len(batch["action"]) if batch else 0,
               "train_policy": train_policy, "kl_coef": kl_coef, "self_mean_rank_in_pool":
               (sum(train_ranks) / len(train_ranks)) if train_ranks else None, "fallbacks": fallbacks,
               "seconds_play": round(t_play, 1), "seconds_total": round(time.time() - t0, 1),
               "games_per_hour": round(len(specs) / max(t_play, 1e-9) * 3600), **upd, **drift, "warnings": warn}
        if stacked_opp is not None:   # 既定（使わない）のときの記録は今と同じ
            rec["stacked_decisions"] = stacked_opp.decisions
            rec["stacked_snapshot_decisions"] = sum(v for k, v in stacked_opp.decisions_by_slot.items() if k > 0)
        if (stacked_opp is not None or learner.runner is not None) and dev.startswith("cuda"):
            mib = 2 ** 20
            rec["gpu_mem_mib"] = {"reserved": round(torch.cuda.memory_reserved() / mib),
                                  "max_reserved": round(torch.cuda.max_memory_reserved() / mib),
                                  "allocated": round(torch.cuda.memory_allocated() / mib)}
        if cfg["cuda_graphs"] and learner.runner is not None:
            rec["graphs"] = {"self": len(learner.runner.graphs), "self_failed": learner.runner.failed}
            if stacked_opp is not None and stacked_opp.runner is not None:
                rec["graphs"].update(opponents=len(stacked_opp.runner.graphs), opponents_failed=stacked_opp.runner.failed)
        write(rec)
        print(f"[{it}/{cfg['iterations']}] {len(specs)} 半荘・判断 {rec['decisions']}、"
              f"{'手の選び方も学習' if train_policy else '価値のネットだけ学習'}、"
              f"KL {drift.get('kl_imitation', float('nan')):.4f}・一致 {drift.get('agreement', float('nan')):.2%}、"
              f"{rec['seconds_total']} 秒" + "".join(f"\n  注意: {w}" for w in warn))

        if it % cfg["save_every"] == 0 or it == cfg["iterations"]:
            path = out / "checkpoints" / f"it_{it:05d}.pt"
            save_ckpt(adapter, path, policy, value, it, cfg)
            snapshots.add(path)
            if slots is not None:
                slots.add(path)
            saves += 1
            if saves % cfg["eval_every"] == 0 or it == cfg["iterations"]:
                t1 = time.time()
                cand = ModelPlayer("candidate", policy, adapter, dev, greedy=True)
                per, comb = run_eval(cand)
                res = guard.observe(it, path, per, comb)
                res["fallbacks"] = cand.fallbacks
                if res["new_best"]:
                    shutil.copyfile(path, out / "best.pt")
                msg = {"better": "牌譜モデルより良い", "same": "牌譜モデルと同じくらい", "warn": "牌譜モデルより少し悪い（誤差の範囲）",
                       "bad": "牌譜モデルよりはっきり悪い"}[res["status"]]
                print(f"  評価 {path.name}: " + fmt(per) + f" → {msg}" + ("、いちばん良い版を更新" if res["new_best"] else ""))
                if res["rollback"]:
                    best = guard.best
                    if best.get("is_imitation"):
                        policy.load_state_dict(imitation.state_dict())
                    else:
                        best_model, ck = adapter.load(best["path"], dev)
                        policy.load_state_dict(best_model.state_dict())
                        value.load_state_dict(ck["value"])
                    opt = torch.optim.Adam([{"params": policy.parameters(), "lr": cfg["lr"]},
                                            {"params": value.parameters(), "lr": cfg["value_lr"]}])
                    kl_coef = min(kl_coef * cfg["rollback_kl_boost"], cfg["kl_coef_max"])
                    res["rolled_back_to"] = best["path"]
                    print(f"  注意: 悪い評価が続いたので {best['path']} に戻し、引き寄せを {kl_coef:.3g} に強めました")
                res["seconds"] = round(time.time() - t1, 1)
                write({"type": "eval", **res})
                if (stacked_opp is not None or learner.runner is not None) and dev.startswith("cuda"):
                    torch.cuda.empty_cache()   # 評価で取っておかれた塊を返す
        save_state(it)

    print(f"終わりました。いちばん良い版: {guard.best['path']}（平均順位 {guard.best['combined']['mean_rank']:.2f}）")
    log.close()
    return guard


if __name__ == "__main__":
    main()
