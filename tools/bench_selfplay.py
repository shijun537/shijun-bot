"""自前モデル同士の自己対戦が、1時間に何半荘回せるかを測る。

  python tools/bench_selfplay.py --seconds 60                               CPU・small・1卓ずつ
  python tools/bench_selfplay.py --device cuda --preset gpu --parallel 64 --workers 4 --fp16 --seconds 120
  python tools/bench_selfplay.py --checkpoint runs/v1/best.pt --device cuda --parallel 64 --seconds 120
  python tools/bench_selfplay.py --policy random --seconds 30               モデルなし（対局を進める処理だけの上限）

自前モデル（training/model.py の PolicyNet）4人で、天鳳ルール（4人・東南戦・赤あり）の半荘を RiichiEnv で打たせ、
次の数字を出します。チェックポイントが無くても、ランダムな重みのモデルで測れます（速さは重みの値に関係しません）。

  - 1時間あたりの半荘数（最後まで打ち終えた半荘で数えたものと、判断の速さから見積もったもの）
  - 1秒あたりの判断の数（打牌・鳴き・立直などの手番の数）
  - 時間の内訳: 対局を進める処理（env）・盤面を数字にする処理（特徴量）・追加の特徴量（extra）・
    モデルの計算（推論。GPU への転送と手の抽選を含む）・選んだ番号を手に直す処理（手の決定）

並列のしかた:
  --parallel K   1つのプロセスで K 卓を同時に進め、待っている判断をまとめて1回でモデルに通す（GPU で効く）
  --workers W    プロセスを W 個立てる（CPU のコアを使い切る。GPU なら各プロセスが同じ GPU を使う）

--extra-feature は、牌効率などの入力を足したときに増える時間だけを測るためのものです。
計算した結果はモデルには入れず、時間だけを「追加の特徴量」に分けて数えます。
  riichienv-shanten   RiichiEnv 組み込みの向聴数・受け入れの特徴量（encode_shanten_efficiency）
  パッケージ.モジュール:関数   自作の関数。Observation を1つ受け取る関数を指定します
"""

import argparse
import importlib
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PHASES = ["env", "features", "extra", "inference", "pick"]
PHASE_NAMES = {"env": "対局を進める処理（env）", "features": "盤面を数字にする処理（特徴量）",
               "extra": "追加の特徴量（extra）", "inference": "モデルの計算（推論）",
               "pick": "番号を手に直す処理（手の決定）", "other": "その他"}


def load_extra(spec):
    if not spec:
        return None
    if spec == "riichienv-shanten":
        return lambda obs: obs.encode_shanten_efficiency()
    mod, _, fn = spec.partition(":")
    if not fn:
        raise SystemExit("--extra-feature は riichienv-shanten か「モジュール:関数」で指定します")
    return getattr(importlib.import_module(mod), fn)


def build_model(args, device):
    import torch
    from training.model import PRESETS, PolicyNet, load
    if args.checkpoint:
        model, _ = load(args.checkpoint, device)
    else:
        torch.manual_seed(args.seed)
        model = PolicyNet(**PRESETS[args.preset]).to(device)
    model.eval()
    if args.fp16:
        model.half()
    return model


class Table:
    """1卓ぶんの対局。待っている判断（席 → Observation）を持つ。"""

    def __init__(self, seed):
        from riichienv import GameRule, RiichiEnv
        self.env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), seed=seed)
        self.pending = self.env.reset()
        self.decisions = 0


def run_worker(wid, args, games_quota, wait_start=None):
    """1つのプロセスの仕事。決めた時刻まで、または決めた数の半荘を打ち終えるまで打つ。

    wait_start は準備（モデルの用意と空回し）が済んだら呼ぶ関数で、全プロセスがそろうまで待ち、締め切りの時刻を返す。
    """
    import random

    import numpy as np
    import torch
    from training.model import ACTIONS, IN_CHANNELS, TILES

    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    rnd = random.Random(args.seed * 1000 + wid)
    gen = torch.Generator(device=device).manual_seed(args.seed * 1000 + wid)
    extra = load_extra(args.extra_feature)
    use_model = args.policy == "model"
    model = build_model(args, device) if use_model else None
    dtype = torch.float16 if args.fp16 else torch.float32

    # 最初の数回は GPU の準備などで遅いので、測る前に空回しする
    if use_model:
        with torch.inference_mode():
            for b in sorted({1, max(1, args.parallel // 2), args.parallel}):
                x = torch.zeros(b, IN_CHANNELS, TILES, dtype=dtype, device=device)
                m = torch.ones(b, ACTIONS, dtype=torch.bool, device=device)
                for _ in range(3):
                    model(x, m).float().cpu()

    if wait_start is not None:
        deadline = wait_start()
    else:
        deadline = time.time() + args.seconds if args.seconds else None

    t = dict.fromkeys(PHASES, 0.0)
    n_decisions = n_forward = n_games = 0
    game_decisions = []
    next_seed = args.seed * 1_000_000 + wid * 100_000
    started = 0
    tables = []

    def open_table():
        nonlocal next_seed, started
        t0 = time.perf_counter()
        tables.append(Table(next_seed))
        t["env"] += time.perf_counter() - t0
        next_seed += 1
        started += 1

    wall0 = time.perf_counter()        # 最初の卓を配る時間も env に数えるので、ここから測る
    for _ in range(min(args.parallel, games_quota) if games_quota else args.parallel):
        open_table()

    while tables:
        if deadline and time.time() >= deadline:
            break
        # 1. 全卓の待っている判断を集めて、盤面を数字にする
        items = []          # (卓, 席, Observation)
        feats, masks = [], []
        for tb in tables:
            for seat, obs in tb.pending.items():
                items.append((tb, seat, obs))
                if use_model:
                    t0 = time.perf_counter()
                    feats.append(np.frombuffer(obs.encode_extended(), dtype=np.float32))
                    masks.append(np.frombuffer(obs.mask(), dtype=np.uint8))
                    t["features"] += time.perf_counter() - t0
                if extra is not None:
                    t0 = time.perf_counter()
                    extra(obs)
                    t["extra"] += time.perf_counter() - t0
        # 2. まとめて1回モデルに通し、確率に沿って手の番号を選ぶ
        if use_model:
            t0 = time.perf_counter()
            with torch.inference_mode():
                x = torch.from_numpy(np.stack(feats)).view(-1, IN_CHANNELS, TILES).to(device, dtype, non_blocking=True)
                m = torch.from_numpy(np.stack(masks)).to(device, non_blocking=True).bool()
                logits = model(x, m).float()
                if args.greedy:
                    picked = logits.argmax(1)
                else:
                    picked = torch.multinomial(torch.softmax(logits, 1), 1, generator=gen).squeeze(1)
                picked = picked.tolist()
            t["inference"] += time.perf_counter() - t0
            n_forward += 1
        # 3. 番号を合法手に直して、卓ごとに1手進める
        t0 = time.perf_counter()
        actions = {}
        for i, (tb, seat, obs) in enumerate(items):
            a = obs.find_action(int(picked[i])) if use_model else None
            if a is None:
                a = rnd.choice(obs.legal_actions())
            actions.setdefault(id(tb), {})[seat] = a
        t["pick"] += time.perf_counter() - t0
        n_decisions += len(items)

        t0 = time.perf_counter()
        still = []
        for tb in tables:
            acts = actions.get(id(tb))
            if acts:
                tb.decisions += len(acts)
                tb.pending = tb.env.step(acts)
            if tb.env.done():
                n_games += 1
                game_decisions.append(tb.decisions)
            else:
                still.append(tb)
        tables[:] = still
        t["env"] += time.perf_counter() - t0
        while len(tables) < args.parallel and (not games_quota or started < games_quota) \
                and not (deadline and time.time() >= deadline):
            open_table()

    return {"worker": wid, "wall": time.perf_counter() - wall0, "times": t, "decisions": n_decisions,
            "forwards": n_forward, "games": n_games, "game_decisions": game_decisions,
            "unfinished": len(tables)}


def _worker_entry(wid, args, quota, queue, ready, go, deadline):
    def wait_start():
        ready.put(wid)
        go.wait()
        return deadline.value or None
    try:
        queue.put(run_worker(wid, args, quota, wait_start))
    except BaseException as e:  # 親に知らせてから終わる
        ready.put(wid)
        queue.put({"worker": wid, "error": repr(e)})
        raise


def env_info(args):
    info = {"python": platform.python_version(), "os": platform.platform(), "cpu_count": os.cpu_count()}
    try:
        import torch
        info["torch"] = torch.__version__
        if args.device.startswith("cuda") and torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        from importlib.metadata import version
        info["riichienv"] = version("riichienv")
    except Exception:
        pass
    return info


def summarize(args, results, wall):
    games = sum(r["games"] for r in results)
    decisions = sum(r["decisions"] for r in results)
    forwards = sum(r["forwards"] for r in results)
    per_game = [d for r in results for d in r["game_decisions"]]
    times = {k: sum(r["times"][k] for r in results) for k in PHASES}
    worker_wall = sum(r["wall"] for r in results)
    times["other"] = max(0.0, worker_wall - sum(times.values()))
    dps = decisions / wall if wall else 0.0
    avg_dec = sum(per_game) / len(per_game) if per_game else None
    return {
        "settings": {k: getattr(args, k) for k in ("device", "preset", "checkpoint", "policy", "parallel", "workers",
                                                    "fp16", "greedy", "threads", "extra_feature", "seconds", "games",
                                                    "seed")},
        "env": env_info(args),
        "wall_seconds": round(wall, 2),
        "hanchan_finished": games,
        "hanchan_unfinished_at_stop": sum(r["unfinished"] for r in results),
        "hanchan_per_hour": round(games / wall * 3600, 1) if wall else 0.0,
        "hanchan_per_hour_from_decisions": round(dps * 3600 / avg_dec, 1) if avg_dec else None,
        "decisions": decisions,
        "decisions_per_second": round(dps, 1),
        "decisions_per_hanchan": round(avg_dec, 1) if avg_dec else None,
        "mean_batch": round(decisions / forwards, 1) if forwards else None,
        "time_share": {k: round(v / worker_wall, 4) if worker_wall else 0.0 for k, v in times.items()},
        "us_per_decision": {k: round(v / decisions * 1e6, 1) if decisions else 0.0 for k, v in times.items()},
    }


def print_report(s):
    print()
    print("=== 自己対戦の速さ ===")
    st = s["settings"]
    print(f"設定: device={st['device']} preset={st['preset']}{' checkpoint=' + st['checkpoint'] if st['checkpoint'] else ''}"
          f" policy={st['policy']} parallel={st['parallel']} workers={st['workers']} fp16={st['fp16']}"
          f"{' extra=' + st['extra_feature'] if st['extra_feature'] else ''}")
    print(f"環境: {s['env']}")
    print(f"測った時間: {s['wall_seconds']} 秒、打ち終えた半荘 {s['hanchan_finished']}（途中で止めた半荘 {s['hanchan_unfinished_at_stop']}）")
    print(f"1時間あたりの半荘: {s['hanchan_per_hour']}（打ち終えた数から）"
          f" / {s['hanchan_per_hour_from_decisions']}（判断の速さから見積もり）")
    print(f"1秒あたりの判断: {s['decisions_per_second']}、1半荘あたりの判断: {s['decisions_per_hanchan']}、"
          f"1回の推論で通した判断の数（平均）: {s['mean_batch']}")
    print("時間の内訳（全プロセスの合計に対する割合 / 判断1回あたりのマイクロ秒）:")
    for k, share in s["time_share"].items():
        print(f"  {PHASE_NAMES[k]:<24} {share * 100:5.1f}%  {s['us_per_decision'][k]:8.1f} us")
    if s["hanchan_finished"] < 2 * max(1, s["hanchan_unfinished_at_stop"]):
        print("注意: 打ち終えた半荘が、途中で止めた半荘に比べて少ないです。早く終わった短い半荘ばかりが数に入るので、"
              "1半荘あたりの判断の数と「判断の速さから見積もり」が少なめにずれます。--seconds を長くするか、"
              "--parallel を小さくして測り直してください。")
    print()
    print("結果（そのまま貼り付けて送れる1行）:")
    print(json.dumps(s, ensure_ascii=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu", help="cpu か cuda")
    ap.add_argument("--preset", default="small", help="モデルの大きさ（tiny / small / gpu）。--checkpoint があれば無視")
    ap.add_argument("--checkpoint", help="学習で作った .pt（無ければランダムな重み）")
    ap.add_argument("--policy", choices=["model", "random"], default="model",
                    help="random にすると、モデルを使わずに対局を進める処理だけの速さを測る")
    ap.add_argument("--parallel", type=int, default=1, help="1つのプロセスで同時に進める卓の数")
    ap.add_argument("--workers", type=int, default=1, help="プロセスの数")
    ap.add_argument("--threads", type=int, default=0,
                    help="各プロセスの PyTorch のスレッド数（0 なら CPU のコア数 ÷ workers）")
    ap.add_argument("--fp16", action="store_true", help="GPU で半精度（float16）で計算する")
    ap.add_argument("--greedy", action="store_true", help="確率で選ばず、いちばん点数の高い手を選ぶ")
    ap.add_argument("--extra-feature", help="時間だけを測る追加の特徴量（riichienv-shanten か モジュール:関数）")
    ap.add_argument("--seconds", type=float, default=60, help="測る時間（秒）。--games を使うときは 0")
    ap.add_argument("--games", type=int, default=0, help="この数の半荘を打ち終えるまで測る（--seconds より優先）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="結果を JSON で保存する")
    args = ap.parse_args(argv)

    if args.fp16 and not args.device.startswith("cuda"):
        print("--fp16 は GPU（--device cuda）のときだけ使います。今回は float32 で測ります。")
        args.fp16 = False
    if args.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("GPU が見えません。CUDA 版の PyTorch が入っているか確かめてください（docs/TRAINING.md）")
    if args.parallel < 1 or args.workers < 1:
        raise SystemExit("--parallel と --workers は 1 以上にします")
    if not args.threads and args.device == "cpu":
        args.threads = max(1, (os.cpu_count() or 1) // args.workers)
    if args.games:
        args.seconds = 0
    if not args.games and args.seconds <= 0:
        raise SystemExit("--seconds か --games のどちらかを指定します")
    load_extra(args.extra_feature)   # 指定の誤りを先に見つける

    quotas = [args.games // args.workers + (1 if w < args.games % args.workers else 0) for w in range(args.workers)] \
        if args.games else [0] * args.workers
    print(f"測っています（{'%d 秒' % args.seconds if args.seconds else '%d 半荘' % args.games}）...", flush=True)
    if args.workers == 1:
        results = [run_worker(0, args, quotas[0])]
    else:
        ctx = mp.get_context("spawn")    # Windows と同じやり方にそろえる
        queue, ready, go, deadline = ctx.Queue(), ctx.Queue(), ctx.Event(), ctx.Value("d", 0.0)
        procs = [ctx.Process(target=_worker_entry, args=(w, args, quotas[w], queue, ready, go, deadline))
                 for w in range(args.workers)]
        for p in procs:
            p.start()
        for _ in procs:              # 全プロセスの準備がそろってから、いっせいに測り始める
            ready.get()
        deadline.value = time.time() + args.seconds if args.seconds else 0.0
        go.set()
        results = [queue.get() for _ in procs]
        for p in procs:
            p.join()
        errors = [r for r in results if "error" in r]
        if errors:
            raise SystemExit(f"プロセスが止まりました: {errors}")
    wall = max(r["wall"] for r in results)

    s = summarize(args, results, wall)
    print_report(s)
    if args.out:
        args.out.write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return s


if __name__ == "__main__":
    main()
