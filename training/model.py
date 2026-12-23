"""shijun-bot の学習用モデル（このリポジトリで書いたもの。MIT ライセンスのコード）。

入力: RiichiEnv の Observation.encode_extended()（215 チャンネル × 34 種類の牌）
出力: RiichiEnv の行動番号 82 通りそれぞれの点数（ロジット）。合法でない手は mask で消します。

牌の並びに沿った 1 次元の畳み込みを積み重ねた、小さな残差ネットワークです。

aux=True のときは、同じ胴体から「その席の最終順位（4通り）」と「その局の収支」も予測する頭を足します。
収支の学び方は aux_loss で選びます: regression（1つの値を当てる）か hlgauss（目盛りごとの確率として当てる分類型）。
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


DELTA_SCALE = 10000.0  # 局の収支は 1万点を 1 として予測する

# 収支の予測を分類型（HL-Gauss）で学ぶときの目盛り（Farebrother ほか "Stop Regressing", ICML 2024）。
# 値の範囲は ±30万点（1局で動く点はこれを超えないので、答えを丸めたり切り捨てたりしない）。
HL_MIN, HL_MAX, HL_BINS = -30.0, 30.0, 241   # 1目盛り 0.25（2,500点）
HL_SIGMA = 0.75 * (HL_MAX - HL_MIN) / (HL_BINS - 1)
AUX_LOSSES = ("regression", "hlgauss")


def hl_gauss_target(y):
    """y: (B,) 収支（1万点を1とした値）→ (B, HL_BINS) の確率。y を中心にした正規分布を目盛りごとに積分する。"""
    if bool(((y < HL_MIN) | (y > HL_MAX)).any()):
        raise ValueError(f"収支が HL-Gauss の範囲（±{HL_MAX * DELTA_SCALE:.0f}点）の外にあります")
    edges = torch.linspace(HL_MIN - 0.5 * (HL_MAX - HL_MIN) / (HL_BINS - 1),
                           HL_MAX + 0.5 * (HL_MAX - HL_MIN) / (HL_BINS - 1), HL_BINS + 1, device=y.device)
    cdf = torch.special.erf((edges[None, :] - y[:, None]) / (HL_SIGMA * 2 ** 0.5))
    mass = cdf[:, 1:] - cdf[:, :-1]
    return mass / mass.sum(1, keepdim=True)


def hl_gauss_centers(device=None):
    return torch.linspace(HL_MIN, HL_MAX, HL_BINS, device=device)


class PolicyNet(nn.Module):
    def __init__(self, channels=64, blocks=4, hidden=256, aux=False, aux_loss="regression"):
        super().__init__()
        if aux_loss not in AUX_LOSSES:
            raise ValueError(f"aux_loss は {AUX_LOSSES} のどれか")
        self.config = {"channels": channels, "blocks": blocks, "hidden": hidden, "aux": aux, "aux_loss": aux_loss}
        self.stem = nn.Sequential(nn.Conv1d(IN_CHANNELS, channels, 3, padding=1), nn.SiLU())
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(channels * TILES, hidden), nn.SiLU(),
                                  nn.Linear(hidden, ACTIONS))
        self.aux_head = self._make_aux() if aux else None

    @property
    def aux_loss(self):
        return self.config.get("aux_loss", "regression")

    def _make_aux(self):
        c, h = self.config["channels"], self.config["hidden"]
        out = 4 + (HL_BINS if self.aux_loss == "hlgauss" else 1)   # 最終順位 4 通り + 局の収支
        return nn.Sequential(nn.Flatten(), nn.Linear(c * TILES, h // 2), nn.SiLU(), nn.Linear(h // 2, out))

    def enable_aux(self, aux_loss="regression"):
        """補助の頭が無いモデル（旧版のチェックポイント）に、あとから足す。"""
        if self.aux_head is None:
            self.config["aux_loss"] = aux_loss
            self.aux_head = self._make_aux().to(next(self.parameters()).device)
            self.config["aux"] = True
        elif self.aux_loss != aux_loss:
            raise ValueError(f"このモデルの収支の予測は {self.aux_loss} で学んだものです（{aux_loss} では続けられません）")

    def forward(self, x, mask=None, with_aux=False):
        """x: (B, 215, 34) float、mask: (B, 82) bool。合法でない手は -1e9 にする。

        with_aux=True なら (手のロジット, 順位のロジット (B, 4), 局の収支の出力) を返す。
        収支の出力は、regression なら (B,) の予測値、hlgauss なら (B, HL_BINS) の目盛りごとのロジット。
        予測値（1万点を1とした値）にするには delta_value() を使う。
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
        return logits, a[:, :4], (a[:, 4] if self.aux_loss == "regression" else a[:, 4:])

    def delta_value(self, delta_out):
        if self.aux_loss == "regression":
            return delta_out
        return (delta_out.float().softmax(-1) * hl_gauss_centers(delta_out.device)).sum(-1)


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
        self.name = f"model:{path}"
        self.fallbacks = 0   # 選んだ番号が合法手に当たらず、最初の合法手を打った回数（0 のはず。打ち比べで数える）
        self.errors = 0      # 使わない（Miai の窓口と同じ形で数えられるように置いておく）

    def new_game(self):
        pass

    @torch.no_grad()
    def act(self, obs):
        x, m = features(obs)
        logits = self.model(torch.from_numpy(x.copy())[None].to(self.device),
                            torch.from_numpy(m)[None].to(self.device))
        action = obs.find_action(int(logits.argmax(1)))
        if action is None:            # 念のため。番号が合法手に当たらなければ最初の合法手（その回数を数える）
            self.fallbacks += 1
            action = obs.legal_actions()[0]
        return action
