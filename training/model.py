"""shijun-bot の学習用モデル（このリポジトリで書いたもの。MIT ライセンスのコード）。

入力: RiichiEnv の Observation.encode_extended()（215 チャンネル × 34 種類の牌）
出力: RiichiEnv の行動番号 82 通りそれぞれの点数（ロジット）。合法でない手は mask で消します。

牌の並びに沿った 1 次元の畳み込みを積み重ねた、小さな残差ネットワークです。
pxr-mahjong とは形が違うので、pxr の重みは読み込めません（docs/TRAINING.md 参照）。
"""

import numpy as np
import torch
from torch import nn

IN_CHANNELS = 215
TILES = 34
ACTIONS = 82

# 大きさの目安。gpu は GPU で本格的に学ぶとき、tiny は CPU での動作確認用
PRESETS = {
    "tiny": {"channels": 16, "blocks": 1, "hidden": 64},
    "small": {"channels": 64, "blocks": 4, "hidden": 256},
    "gpu": {"channels": 192, "blocks": 12, "hidden": 512},
}


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(ch, ch, 3, padding=1, bias=False), nn.GroupNorm(8 if ch % 8 == 0 else 1, ch), nn.SiLU(),
            nn.Conv1d(ch, ch, 3, padding=1, bias=False), nn.GroupNorm(8 if ch % 8 == 0 else 1, ch),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.body(x))


class PolicyNet(nn.Module):
    def __init__(self, channels=64, blocks=4, hidden=256):
        super().__init__()
        self.config = {"channels": channels, "blocks": blocks, "hidden": hidden}
        self.stem = nn.Sequential(nn.Conv1d(IN_CHANNELS, channels, 3, padding=1), nn.SiLU())
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(channels * TILES, hidden), nn.SiLU(),
                                  nn.Linear(hidden, ACTIONS))

    def forward(self, x, mask=None):
        """x: (B, 215, 34) float、mask: (B, 82) bool。合法でない手は -1e9 にする。"""
        logits = self.head(self.blocks(self.stem(x)))
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return logits


def features(obs):
    """Observation を (215, 34) の float32 配列と (82,) の bool 配列にする。"""
    x = np.frombuffer(obs.encode_extended(), dtype=np.float32).reshape(IN_CHANNELS, TILES)
    m = np.frombuffer(obs.mask(), dtype=np.uint8).astype(bool)
    return x, m


def build(config):
    """config（チェックポイントに入っている形）からモデルを作る。arch が "pxr" なら training/model_pxr.py の型。"""
    config = dict(config)
    if config.pop("arch", "conv") == "pxr":
        from training.model_pxr import PxrNet
        return PxrNet(**config)
    return PolicyNet(**config)


def featurizer(model):
    """そのモデルが読む特徴を作る関数（pxr 型は河のセルの表が足された形）。"""
    if getattr(model, "config", {}).get("arch") == "pxr":
        from training.model_pxr import features_pxr
        return features_pxr
    return features


def save(path, model, step, extra=None):
    torch.save({"format": "shijun-bot-policy-v1", "config": model.config, "model": model.state_dict(),
                "step": step, **(extra or {})}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("format") != "shijun-bot-policy-v1":
        raise ValueError(f"{path} は shijun-bot の学習で作ったチェックポイントではありません")
    model = build(ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


class ModelAgent:
    """学習したモデルで手を選ぶプレイヤー。act(obs) で合法手を1つ返す（RiichiEnv の手番ループ用）。"""

    def __init__(self, path, device="cpu"):
        self.model, ck = load(path, device)
        self.featurize = featurizer(self.model)
        self.device = device
        self.step = ck.get("step")

    def new_game(self):
        pass

    @torch.no_grad()
    def act(self, obs):
        x, m = self.featurize(obs)
        logits = self.model(torch.from_numpy(x.copy())[None].to(self.device),
                            torch.from_numpy(m)[None].to(self.device))
        action = obs.find_action(int(logits.argmax(1)))
        if action is None:            # 念のため。番号が合法手に当たらなければ最初の合法手
            action = obs.legal_actions()[0]
        return action
