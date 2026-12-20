"""牌譜の手をまねる教師あり学習。

  # CPU での動作確認（数分）
  python -m training.train --data data/riichilab/games4p --out runs/tiny --preset tiny --steps 200 --batch 64

  # GPU で本格的に（docs/TRAINING.md 参照）
  python -m training.train --data data/riichilab/games4p --out runs/v1 --preset gpu --device cuda \
      --steps 200000 --batch 1024 --workers 8

出力: runs/<名前>/last.pt（最新）、best.pt（確認用データの正解率がいちばん高いもの）、log.jsonl
--init に .pt を渡すと、その重みから続きを学びます（このリポジトリで作ったチェックポイントだけ）。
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
from training.model import PRESETS, PolicyNet, featurizer, load, save  # noqa: E402


def new_model(arch, preset):
    if arch == "pxr":
        from training.model_pxr import PRESETS as PXR_PRESETS, PxrNet
        return PxrNet(**PXR_PRESETS[preset])
    return PolicyNet(**PRESETS[preset])


@torch.no_grad()
def evaluate(model, loader, device, max_batches):
    model.eval()
    n = loss = correct = 0
    for i, (x, m, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, m, y = x.to(device), m.to(device), y.to(device)
        logits = model(x, m)
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    model.train()
    return {"valid_loss": loss / max(n, 1), "valid_acc": correct / max(n, 1), "valid_n": n}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="tools/build_dataset.py の出力フォルダ")
    ap.add_argument("--out", type=Path, required=True, help="チェックポイントとログの保存先")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="small", help="モデルの大きさ")
    ap.add_argument("--arch", choices=["conv", "pxr"], default="conv",
                    help="モデルの型。conv: 今の畳み込み、pxr: 誰がどの牌を捨てたかを読む型（training/model_pxr.py）")
    ap.add_argument("--init", type=Path, help="この重みから続きを学ぶ（このリポジトリのチェックポイント）")
    ap.add_argument("--learn-from", choices=["all", "top2", "top1"], default="top2",
                    help="どの席の手を手本にするか（初期値 top2: 各局の最終順位が上位2人）")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=0, help="牌譜を読む並列数（GPU では 4〜8 を推奨）")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--valid-ratio", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    files = sorted(args.data.glob("**/*.json.gz"))
    if len(files) < 2:
        sys.exit(f"{args.data} に牌譜がありません。tools/download_archives.py と tools/build_dataset.py を先に実行してください。")
    train_files, valid_files = split_files(files, args.valid_ratio, args.seed)
    if not valid_files:
        valid_files = train_files[-1:]
    print(f"牌譜 {len(files)} 局（学習 {len(train_files)}・確認 {len(valid_files)}）、手本: {args.learn_from}")

    if args.init:
        model, ck = load(args.init, args.device)
        start = int(ck.get("step") or 0)
        print(f"{args.init} から続きを学びます（{start} 歩目から）")
    else:
        model, start = new_model(args.arch, args.preset).to(args.device), 0
    model.train()
    print(f"モデル {model.config}、{sum(p.numel() for p in model.parameters()):,} パラメータ")

    feat = featurizer(model)
    train = DataLoader(DecisionStream(train_files, args.learn_from, seed=args.seed, featurize=feat),
                       batch_size=args.batch,
                       collate_fn=collate, num_workers=args.workers, persistent_workers=args.workers > 0)
    valid = DataLoader(DecisionStream(valid_files, args.learn_from, shuffle_buffer=1, repeat=False, featurize=feat),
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
    for step, (x, m, y) in enumerate(train, 1):
        x, m, y = x.to(args.device), m.to(args.device), y.to(args.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x, m)
        loss = F.cross_entropy(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        seen += len(y)
        run_loss += loss.item()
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
            meta = {"learn_from": args.learn_from, "data": str(args.data), "valid_acc": rec["valid_acc"]}
            save(args.out / "last.pt", model, start + step, meta)
            if rec["valid_acc"] > best:
                best = rec["valid_acc"]
                save(args.out / "best.pt", model, start + step, meta)
        if step >= args.steps:
            break
    print(f"終わりました: {step} 歩、確認用データの最高正解率 {best:.3f} → {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
