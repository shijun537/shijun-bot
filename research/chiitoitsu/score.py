"""段2・3: 選んだ場面をモデルに打たせ、打牌の種類ごとの確率と argmax を書く（PC。riichienv と torch が要る）。

  (a)  今の入力のまま
  (b′) channel_map.json の「3つの形の最小」のチャンネルを、通常の手だけで計算し直した入力（lean の組だけ）
argmax は ModelAgent と同じく合法手の中の最大。打牌でない手（立直・槓・和了）が最大なら kind は null。

  python research/chiitoitsu/score.py --sample runs/chiitoitsu/sample.jsonl.gz \
      --model e8-imit=runs/<e8>/best.pt --model it_01000=runs/<自己対戦>/it_01000.pt \
      --channel-map runs/chiitoitsu/channel_map.json --out runs/chiitoitsu/scores.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.inputs import rewrite  # noqa: E402
from research.chiitoitsu.pc_common import discard_steps, find_obs  # noqa: E402


def kind_probs(model, x, m, obs):
    """(打牌の種類ごとの確率 {kind: p}, argmax の種類 or None)。"""
    import torch
    from riichienv import ActionType
    with torch.no_grad():
        logits = model(torch.from_numpy(x.copy())[None], torch.from_numpy(m)[None])[0]
    p = torch.softmax(logits.float(), -1).numpy()
    best = int(logits.argmax())
    probs, arg = {}, None
    for a in obs.legal_actions():
        i = a.encode()
        if a.action_type == ActionType.DISCARD:
            k = int(a.tile) // 4
            probs[k] = probs.get(k, 0.0) + float(p[i])
            if i == best:
                arg = k
    return {str(k): round(v, 6) for k, v in probs.items()}, arg


def main(argv=None):
    import numpy as np
    from training.model import features, load
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True, help="名前=チェックポイントの道筋（2つ以上でもよい）")
    ap.add_argument("--channel-map", type=Path, help="probe_channels.py の出力。無ければ (b′) は出さない")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    models = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        models[name] = load(path, "cpu")[0]
    cmap = json.loads(args.channel_map.read_text(encoding="utf-8")) if args.channel_map else None
    with gzip.open(args.sample, "rt", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    by_file = defaultdict(list)
    for r in recs:
        by_file[r["file"]].append(r)
    n_out = missing = 0
    with gzip.open(args.out, "wt", encoding="utf-8") as fo:
        for fi, (path, rs) in enumerate(sorted(by_file.items())):
            steps = discard_steps(path)
            for r in rs:
                hit = find_obs(steps, r)
                if hit is None:
                    missing += 1
                    continue
                obs = hit[0]
                x, m = features(obs)
                variants = [("a", np.array(x, copy=True))]
                if cmap is not None and r["set"] == "lean":
                    xb = rewrite(x, r["hand"], cmap, r.get("visible"), r.get("dora"))
                    variants.append(("b", xb))
                changed = bool(len(variants) > 1 and not np.array_equal(variants[0][1], variants[1][1]))
                for name, model in models.items():
                    for v, xv in variants:
                        probs, arg = kind_probs(model, xv, m, obs)
                        fo.write(json.dumps({"id": r["id"], "set": r["set"], "sub": r["sub"], "model": name,
                                             "variant": v, "changed": changed, "argmax": arg, "p": probs}) + "\n")
                        n_out += 1
            if fi % 200 == 0:
                print(f"  {fi + 1}/{len(by_file)} 半荘", flush=True)
    print(f"{n_out} 行を {args.out} に書きました（引き当てられなかった場面 {missing} 件）")


if __name__ == "__main__":
    main()
