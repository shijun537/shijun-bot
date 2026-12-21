"""牌譜の手をまねる教師あり学習。

  # CPU での動作確認（数分）
  python -m training.train --data data/riichilab/games4p --out runs/tiny --preset tiny --steps 200 --batch 64

  # GPU で本格的に（docs/TRAINING.md 参照）
  python -m training.train --data data/riichilab/games4p --out runs/v1 --preset gpu --device cuda \
      --steps 200000 --batch 1024 --workers 8

出力: runs/<名前>/last.pt（最新）、best.pt（確認用データの正解率がいちばん高いもの）、log.jsonl
--init に .pt を渡すと、その重みから続きを学びます（このリポジトリで作ったチェックポイントだけ）。

--aux を付けると、打つ手に加えて「その席の最終順位」と「その局の収支」も一緒に予測させます
（補助の予測目標。囲碁の KataGo で学習を速めた工夫）。予測は学習を助けるためだけで、打ち方には使いません。
足す前と後を比べるときは、--aux 以外の設定（--seed・--steps・データ）をそろえます。
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.data import DecisionStream, collate, split_files  # noqa: E402
from training.model import AUX_LOSSES, DELTA_SCALE, PRESETS, PolicyNet, hl_gauss_target, load, save  # noqa: E402


def losses(model, x, m, y, rank, delta, rank_weight, delta_weight):
    """(合計の損失, 手の損失, 手のロジット, 順位のロジット か None, 収支の予測 か None)。"""
    if model.aux_head is None:
        logits = model(x, m)
        pol = F.cross_entropy(logits.float(), y)
        return pol, pol, logits, None, None
    logits, rank_logits, delta_out = model(x, m, with_aux=True)
    pol = F.cross_entropy(logits.float(), y)
    r = F.cross_entropy(rank_logits.float(), rank)
    target = delta / DELTA_SCALE
    if model.aux_loss == "hlgauss":
        d = -(hl_gauss_target(target) * F.log_softmax(delta_out.float(), -1)).sum(-1).mean()
    else:
        d = F.smooth_l1_loss(delta_out.float(), target)
    return pol + rank_weight * r + delta_weight * d, pol, logits, rank_logits, model.delta_value(delta_out)


@torch.no_grad()
def evaluate(model, loader, device, max_batches):
    model.eval()
    n = loss = correct = rank_ok = delta_err = 0
    for i, (x, m, y, rank, delta) in enumerate(loader):
        if i >= max_batches:
            break
        x, m, y, rank, delta = x.to(device), m.to(device), y.to(device), rank.to(device), delta.to(device)
        _, pol, logits, rank_logits, delta_pred = losses(model, x, m, y, rank, delta, 0.0, 0.0)
        loss += pol.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        if rank_logits is not None:
            rank_ok += (rank_logits.argmax(1) == rank).sum().item()
            delta_err += (delta_pred * DELTA_SCALE - delta).abs().sum().item()
        n += len(y)
    model.train()
    rec = {"valid_loss": loss / max(n, 1), "valid_acc": correct / max(n, 1), "valid_n": n}
    if model.aux_head is not None:
        rec.update({"valid_rank_acc": rank_ok / max(n, 1), "valid_delta_mae": delta_err / max(n, 1)})
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="tools/build_dataset.py の出力フォルダ")
    ap.add_argument("--out", type=Path, required=True, help="チェックポイントとログの保存先")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="small", help="モデルの大きさ")
    ap.add_argument("--init", type=Path, help="この重みから続きを学ぶ（このリポジトリのチェックポイント）")
    ap.add_argument("--learn-from", choices=["all", "top2", "top1", "ucb"], default="top2",
                    help="どの席の手を手本にするか（初期値 top2: 各局の最終順位が上位2人。"
                         "ucb: 上限で選んだ打ち手の席、training/players.py）")
    ap.add_argument("--valid-learn-from", choices=["all", "top2", "top1", "ucb"],
                    help="確認用データの席の選び方（初期値は --learn-from と同じ）。手本の選び方を比べるときは"
                         "両方の案で同じものにそろえる")
    ap.add_argument("--ucb-max", type=float, default=2.50, help="ucb のとき、上限（平均順位+1.96×標準誤差）の最大")
    ap.add_argument("--min-games", type=int, default=200, help="ucb のとき、打ち手に要る局数")
    ap.add_argument("--exclude-ids", default="", help="ucb のとき、手本から外す打ち手の bot_id（カンマ区切り）")
    ap.add_argument("--exclude-name", default="", help="ucb のとき、名前がこの正規表現に合う打ち手も外す")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=0, help="牌譜を読む並列数（GPU では 4〜8 を推奨）")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--valid-ratio", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aux", action="store_true",
                    help="最終順位とその局の収支も一緒に予測させる（補助の予測目標）")
    ap.add_argument("--until", default=None,
                    help="この時刻（この PC の時刻、例 2026-12-22T04:30）を過ぎたら、次の確認（--eval-every ごと）で保存して終える")
    ap.add_argument("--aux-rank-weight", type=float, default=0.5, help="--aux の順位の損失の重み")
    ap.add_argument("--aux-delta-weight", type=float, default=0.5, help="--aux の収支の損失の重み")
    ap.add_argument("--aux-loss", choices=AUX_LOSSES, default="regression",
                    help="--aux の収支の学び方。regression: 1つの値を当てる（初期値）、"
                         "hlgauss: 目盛りごとの確率として当てる分類型（Stop Regressing, ICML 2024）")
    args = ap.parse_args(argv)
    until = None
    if args.until:
        import datetime as _dt
        until = _dt.datetime.fromisoformat(args.until)

    torch.manual_seed(args.seed)
    files = sorted(args.data.glob("**/*.json.gz"))
    if len(files) < 2:
        sys.exit(f"{args.data} に牌譜がありません。tools/download_archives.py と tools/build_dataset.py を先に実行してください。")
    train_files, valid_files = split_files(files, args.valid_ratio, args.seed)
    if not valid_files:
        valid_files = train_files[-1:]
    print(f"牌譜 {len(files)} 局（学習 {len(train_files)}・確認 {len(valid_files)}）、手本: {args.learn_from}")
    valid_from = args.valid_learn_from or args.learn_from
    selector = None
    if "ucb" in (args.learn_from, valid_from):
        from training.players import PlayerSelector
        selector = PlayerSelector(files, args.data, args.ucb_max, args.min_games,
                                  [x for x in args.exclude_ids.split(",") if x.strip()], args.exclude_name)
        rep = selector.report(train_files, valid_files)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "players.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"打ち手: {rep['selected_bots']} 体を手本に（外す {len(rep['rule']['excluded_ids'])} 体）、"
              f"手本の席 学習 {rep['train_seats']:,}・確認 {rep['valid_seats']:,}、"
              f"対局の情報が無い牌譜 {rep['files_without_game_info']} 局 → {args.out / 'players.json'}")
        if rep["excluded_with_seats"]:
            sys.exit(f"外した打ち手に手本の席があります: {rep['excluded_with_seats']}")
        if not rep["train_seats"]:
            sys.exit("手本の席が 0 です。games.json があるか、--min-games・--ucb-max を確かめてください。")

    if args.init:
        model, ck = load(args.init, args.device)
        start = int(ck.get("step") or 0)
        print(f"{args.init} から続きを学びます（{start} 歩目から）")
    else:
        model, start = PolicyNet(**PRESETS[args.preset], aux=args.aux, aux_loss=args.aux_loss).to(args.device), 0
    if args.aux:
        try:
            model.enable_aux(args.aux_loss)
        except ValueError as e:
            sys.exit(str(e))
    model.train()
    print(f"モデル {model.config}、{sum(p.numel() for p in model.parameters()):,} パラメータ")

    train = DataLoader(DecisionStream(train_files, args.learn_from, seed=args.seed, selector=selector),
                       batch_size=args.batch, collate_fn=collate, num_workers=args.workers,
                       persistent_workers=args.workers > 0)
    valid = DataLoader(DecisionStream(valid_files, valid_from, shuffle_buffer=1, repeat=False, selector=selector),
                       batch_size=args.batch, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = min(1000, max(1, args.steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))))
    use_amp = args.device.startswith("cuda")

    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "log.jsonl").open("a")
    best, t0, seen, run_loss, run_acc = -1.0, time.time(), 0, 0.0, 0.0
    step = 0
    for step, (x, m, y, rank, delta) in enumerate(train, 1):
        x, m, y = x.to(args.device), m.to(args.device), y.to(args.device)
        rank, delta = rank.to(args.device), delta.to(args.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss, pol, logits, _, _ = losses(model, x, m, y, rank, delta, args.aux_rank_weight,
                                             args.aux_delta_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        seen += len(y)
        run_loss += pol.item()        # 表示は手の損失だけ（--aux の有無で比べられるように）
        run_acc += (logits.argmax(1) == y).float().mean().item()
        if step % args.eval_every == 0 or step == args.steps:
            k = args.eval_every if step % args.eval_every == 0 else step % args.eval_every
            rec = {"step": start + step, "train_loss": run_loss / k, "train_acc": run_acc / k,
                   "samples_per_sec": seen / (time.time() - t0), **evaluate(model, valid, args.device,
                                                                            args.eval_batches)}
            run_loss = run_acc = 0.0
            print(json.dumps(rec, ensure_ascii=False))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            meta = {"learn_from": args.learn_from, "valid_learn_from": valid_from, "data": str(args.data),
                    "valid_acc": rec["valid_acc"],
                    "aux": bool(model.aux_head is not None),
                    "aux_loss": model.aux_loss if model.aux_head is not None else None}
            save(args.out / "last.pt", model, start + step, meta)
            if rec["valid_acc"] > best:
                best = rec["valid_acc"]
                save(args.out / "best.pt", model, start + step, meta)
            if until is not None:
                import datetime as _dt
                if _dt.datetime.now() >= until:
                    print(f"--until {args.until} を過ぎたので、{step} 歩で終えます")
                    break
        if step >= args.steps:
            break
    print(f"終わりました: {step} 歩、確認用データの最高正解率 {best:.3f} → {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
