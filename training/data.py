"""学習用の牌譜（tools/build_dataset.py が作る 1局1ファイルの gzip JSONL）から、
(盤面の特徴, 合法手の mask, 実際に打たれた手の番号, その席の最終順位, その局の収支) を作って流す。
最終順位と局の収支は、--aux で「一緒に予測させる」ときの答えに使います（使わないときは無視されます）。

判断の場面は牌譜からその場で作ります（全部を書き出すと 1日ぶんで数十GBになるため）。
"""

import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from build_dataset import iter_decisions  # noqa: E402

from training.model import features  # noqa: E402


def final_scores(events):
    """最後の局の開始時の持ち点に、その局の点の移動を足して、最終の持ち点を出す。"""
    scores = None
    for e in events:
        if e.get("type") == "start_kyoku" and e.get("scores"):
            scores = list(e["scores"])
        elif e.get("type") in ("hora", "ryukyoku") and scores and e.get("deltas"):
            scores = [s + d for s, d in zip(scores, e["deltas"])]
        elif e.get("type") == "end_game" and e.get("scores"):
            return list(e["scores"])
    return scores


def seats_to_learn(path, learn_from, selector=None):
    """どの席の手を手本にするか。all: 4人全員、top2: 最終順位が上位2人、top1: 1位だけ、
    ucb: 選んだ打ち手の席（training/players.py の PlayerSelector を selector に渡す）。"""
    if learn_from == "ucb":
        if selector is None:
            raise ValueError("--learn-from ucb には打ち手の選び方（PlayerSelector）が要ります")
        return selector.seats(path)
    if learn_from == "all":
        return [0, 1, 2, 3]
    events = [json.loads(line) for line in gzip.decompress(Path(path).read_bytes()).splitlines() if line.strip()]
    scores = final_scores(events)
    if not scores:
        return [0, 1, 2, 3]
    order = sorted(range(4), key=lambda s: (-scores[s], s))   # 同点は席の若い方を上に（天鳳と同じ）
    return sorted(order[:{"top1": 1, "top2": 2}[learn_from]])


def split_files(files, valid_ratio=0.02, seed=0):
    """局のファイルを学習用と確認用に分ける（同じ局の場面が両方に混ざらないように局単位で）。"""
    files = sorted(files)
    rnd = random.Random(seed)
    valid = [f for f in files if rnd.random() < valid_ratio]
    vs = set(valid)
    return [f for f in files if f not in vs], valid


class DecisionStream(IterableDataset):
    """局のファイルを順に読み、判断の場面を1つずつ返す。shuffle_buffer で近くの場面を混ぜる。"""

    def __init__(self, files, learn_from="top2", shuffle_buffer=20000, repeat=True, seed=0, selector=None):
        self.files, self.learn_from, self.selector = list(files), learn_from, selector
        self.shuffle_buffer, self.repeat, self.seed = shuffle_buffer, repeat, seed

    def _samples(self, files):
        for f in files:
            try:
                seats = seats_to_learn(f, self.learn_from, self.selector)
                if not seats:
                    continue
                for seat, obs, act, rank, delta in iter_decisions(f, seats, with_labels=True):
                    x, m = features(obs)
                    a = act.encode()
                    if not m[a]:      # 牌譜の手が合法手に無い場面は使わない（ルールの違いなど）
                        continue
                    yield x.copy(), m.copy(), a, rank, delta
            except Exception as e:  # 1局の読み込み失敗で学習を止めない
                print(f"読めなかった局: {Path(f).name}（{str(e)[:120]}）", file=sys.stderr)

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rnd = random.Random(self.seed + wid)
        epoch = 0
        while True:
            files = self.files[wid::nw]
            rnd.shuffle(files)
            buf = []
            for s in self._samples(files):
                if len(buf) < self.shuffle_buffer:
                    buf.append(s)
                    continue
                i = rnd.randrange(len(buf))
                yield buf[i]
                buf[i] = s
            rnd.shuffle(buf)
            yield from buf
            epoch += 1
            if not self.repeat:
                return


def collate(batch):
    """(特徴, mask, 手, 最終順位, 局の収支) の tensor を返す。"""
    x = torch.from_numpy(np.stack([b[0] for b in batch]))
    m = torch.from_numpy(np.stack([b[1] for b in batch]))
    y = torch.tensor([b[2] for b in batch], dtype=torch.long)
    rank = torch.tensor([b[3] for b in batch], dtype=torch.long)
    delta = torch.tensor([b[4] for b in batch], dtype=torch.float32)
    return x, m, y, rank, delta
