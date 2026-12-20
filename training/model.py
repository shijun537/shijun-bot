"""shijun-bot の学習用モデル（このリポジトリで書いたもの。MIT ライセンスのコード）。

入力: RiichiEnv の Observation.encode_extended()（215 チャンネル × 34 種類の牌）
出力: RiichiEnv の行動番号 82 通りそれぞれの点数（ロジット）。合法でない手は mask で消します。

牌の並びに沿った 1 次元の畳み込みを積み重ねた、小さな残差ネットワークです。

aux=True のときは、同じ胴体から「その席の最終順位（4通り）」と「その局の収支」も予測する頭を足します。
これは学習を助けるためだけのもので（KataGo の補助の予測目標と同じ考え方）、打つ手の選び方には使いません。
後で自己対戦をするときの「局面の見込み」の土台にもなります。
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


AUX_OUT = 5          # 最終順位 4 通り + 局の収支 1 つ
DELTA_SCALE = 10000.0  # 局の収支は 1万点を 1 として予測する


class PolicyNet(nn.Module):
    def __init__(self, channels=64, blocks=4, hidden=256, aux=False):
        super().__init__()
        self.config = {"channels": channels, "blocks": blocks, "hidden": hidden, "aux": aux}
        self.stem = nn.Sequential(nn.Conv1d(IN_CHANNELS, channels, 3, padding=1), nn.SiLU())
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(channels * TILES, hidden), nn.SiLU(),
                                  nn.Linear(hidden, ACTIONS))
        self.aux_head = self._make_aux() if aux else None

    def _make_aux(self):
        c, h = self.config["channels"], self.config["hidden"]
        return nn.Sequential(nn.Flatten(), nn.Linear(c * TILES, h // 2), nn.SiLU(), nn.Linear(h // 2, AUX_OUT))

    def enable_aux(self):
        """補助の頭が無いモデル（旧版のチェックポイント）に、あとから足す。"""
        if self.aux_head is None:
            self.aux_head = self._make_aux().to(next(self.parameters()).device)
            self.config["aux"] = True

    def forward(self, x, mask=None, with_aux=False):
        """x: (B, 215, 34) float、mask: (B, 82) bool。合法でない手は -1e9 にする。

        with_aux=True なら (手のロジット, 順位のロジット (B, 4), 局の収支の予測 (B,)) を返す。
        """
        h = self.blocks(self.stem(x))
        logits = self.head(h)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        if not with_aux:
            return logits
        if self.aux_head is None:
            raise ValueError("このモデルには補助の頭がありません（--aux で学習したモデルだけ）")
        a = self.aux_head(h)
        return logits, a[:, :4], a[:, 4]


def features(obs):
    """Observation を (215, 34) の float32 配列と (82,) の bool 配列にする。"""
    x = np.frombuffer(obs.encode_extended(), dtype=np.float32).reshape(IN_CHANNELS, TILES)
    m = np.frombuffer(obs.mask(), dtype=np.uint8).astype(bool)
    return x, m


def save(path, model, step, extra=None):
    torch.save({"format": "shijun-bot-policy-v1", "config": model.config, "model": model.state_dict(),
                "step": step, **(extra or {})}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("format") != "shijun-bot-policy-v1":
        raise ValueError(f"{path} は shijun-bot の学習で作ったチェックポイントではありません")
    model = PolicyNet(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


class ModelAgent:
    """学習したモデルで手を選ぶプレイヤー。act(obs) で合法手を1つ返す（RiichiEnv の手番ループ用）。"""

    def __init__(self, path, device="cpu"):
        self.model, ck = load(path, device)
        self.device = device
        self.step = ck.get("step")

    def new_game(self):
        pass

    @torch.no_grad()
    def act(self, obs):
        x, m = features(obs)
        logits = self.model(torch.from_numpy(x.copy())[None].to(self.device),
                            torch.from_numpy(m)[None].to(self.device))
        action = obs.find_action(int(logits.argmax(1)))
        if action is None:            # 念のため。番号が合法手に当たらなければ最初の合法手
            action = obs.legal_actions()[0]
        return action
