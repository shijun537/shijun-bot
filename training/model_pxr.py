"""「誰がどの牌を捨てたか」を読む型のモデル（pxr 型）。このリポジトリで書いたコード（MIT）。

pxr-mahjong（Shintaro Minami 氏、コードは MIT）の「PxR（player × river）」という考え方を参考に、
このリポジトリの入力と出力に合わせて小さく書き直したものです。pxr-mahjong のコードはそのまま写しておらず、
pxr の学習済みの重み（CC BY-NC 4.0）も使いません（形も違うので読み込めません）。NOTICE.md 参照。

今のモデル（training/model.py の PolicyNet）との違い:
  - 今のモデルは、215 種類の特徴を「牌の種類 34 列」に並べた表を、畳み込みで眺めます。
    河の情報は「その牌が何枚切られたか」のようにまとめた形でしか入りません。
  - この型は、河の牌を1枚ずつ「セル」として持ちます（誰が・何番目に・何を切ったか、立直宣言牌か、
    立直の後か、鳴かれたか、手出しかツモ切りか）。
  - 「席 × 牌の種類」の読み取りトークン（他家3人 × 34 種類 = 102 個）が、河のセルに注意を向けます。
    注意の向け方には「そのトークンの牌とセルの牌の関係」（同じ牌・スジ・隣など、萬筒索を区別しない）、
    「同じ席か」「何巡前か」を足します。これが「この人はこの牌を通すか」を読む部分です。
  - そのあと、自分の手の 34 トークンと読み取りトークンなどを合わせた 140 トークンで自己注意を重ね、
    打牌は牌の種類ごとのトークンから、ほかの手（立直・鳴き・和了・パス）は全体のトークンから出します。

入出力は今のモデルと同じです（行動番号 82 通りのロジット、合法でない手は mask で消す）。
特徴は features_pxr() で作り、今の encode_extended()（215×34）の下に河のセルの表（29 行）を足した
(244, 34) の配列にしています。こうすると学習のデータの流れ（training/data.py）をそのまま使えます。
"""

import base64
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from training.model import ACTIONS, IN_CHANNELS, TILES, features

SEATS = 4
CELLS = 96                      # 河のセルの最大数（4人ぶん。多すぎるときは古い順に捨てる）
CELL_F = 9                      # セル1つの数値の数（下の CELL_* の順）
EXTRA_ROWS = math.ceil(CELLS * CELL_F / TILES)       # 29 行
PXR_ROWS = IN_CHANNELS + EXTRA_ROWS                   # 244 行
CELL_KIND, CELL_RED, CELL_SEAT, CELL_POS, CELL_AGO, CELL_RIICHI_TILE, CELL_AFTER_RIICHI, CELL_CALLED, CELL_HAND = \
    range(CELL_F)
# CELL_HAND: 0 わからない、1 ツモ切り、2 手出し（最後の手出しより後の牌は全部ツモ切りとわかる）
AGO_EDGES = (1, 2, 3, 4, 5, 6, 8, 10, 13, 17)        # 「その人の何巡前か」の区切り
AGO_BUCKETS = len(AGO_EDGES) + 1
POS_MAX = 24
NEG = -1e4

PRESETS = {
    "tiny": {"d": 32, "heads": 2, "read_layers": 1, "joint_layers": 1},
    "small": {"d": 96, "heads": 4, "read_layers": 2, "joint_layers": 3},
    "gpu": {"d": 192, "heads": 8, "read_layers": 3, "joint_layers": 6},
}


# ---------------------------------------------------------------- 牌どうしの関係（萬筒索を区別しない）
def _relation_table():
    """(34, 34) の「牌 i から見た牌 j の関係」の番号。数牌は同じ色か・数の差、字牌は風か三元か。"""
    def kind(t):
        return ("num", t // 9, t % 9) if t < 27 else ("wind", None, t - 27) if t < 31 else ("dragon", None, t - 31)

    names, table = {}, np.zeros((TILES, TILES), dtype=np.int64)
    for i in range(TILES):
        for j in range(TILES):
            (ki, si, ni), (kj, sj, nj) = kind(i), kind(j)
            if i == j:
                key = "same"
            elif ki == kj == "num":
                key = f"{'suit' if si == sj else 'other'}{nj - ni:+d}"
            else:
                key = f"{ki}>{kj}"
            table[i, j] = names.setdefault(key, len(names))
    return torch.from_numpy(table), len(names)


REL_TABLE, REL_N = _relation_table()
REL_NONE = REL_N                 # 牌の無いトークン（席・全体）との関係
REL_BUCKETS = REL_N + 1


def tile_class(kinds):
    """萬筒索を区別しない牌の種類（1〜9 の数、風、三元）= 11 通り。"""
    return torch.where(kinds < 27, kinds % 9, torch.where(kinds < 31, 9, 10))


# ---------------------------------------------------------------- 特徴（河のセル）
def _obs_state(obs):
    """Observation の中身（河・鳴き・立直宣言牌・最後の手出し）を dict で取り出す。"""
    return json.loads(base64.b64decode(obs.serialize_to_base64()))


def river_cells(state):
    """(CELLS, CELL_F) の int 配列と、使ったセルの数。席は自分から見た相対（0 自分、1 下家、2 対面、3 上家）。"""
    me = int(state["player_id"])
    called = set()
    for melds in state.get("melds") or []:
        for m in melds or []:
            t = m.get("called_tile")
            if t is not None and m.get("from_who", -1) >= 0:
                called.add(int(t))
    riichi_tiles = state.get("riichi_sutehais") or [None] * SEATS
    last_ted = state.get("last_tedashis") or [None] * SEATS
    rows = []
    for seat, river in enumerate(state.get("discards") or []):
        river = [int(t) for t in river]
        n = len(river)
        r_idx = river.index(riichi_tiles[seat]) if riichi_tiles[seat] is not None and riichi_tiles[seat] in river \
            else None
        t_idx = river.index(last_ted[seat]) if last_ted[seat] is not None and last_ted[seat] in river else None
        for i, t in enumerate(river):
            hand = 0
            if t_idx is not None:
                hand = 2 if i == t_idx else 1 if i > t_idx else 0
            rows.append((t // 4, int(t in (16, 52, 88)), (seat - me) % SEATS, min(i, POS_MAX - 1), n - 1 - i,
                         int(r_idx is not None and i == r_idx), int(r_idx is not None and i > r_idx),
                         int(t in called), hand))
    rows.sort(key=lambda r: r[4])                 # 新しい順に並べ、入りきらないときは古い牌から落とす
    rows = rows[:CELLS]
    out = np.zeros((CELLS, CELL_F), dtype=np.int64)
    if rows:
        out[:len(rows)] = np.asarray(rows, dtype=np.int64)
    return out, len(rows)


def features_pxr(obs):
    """(244, 34) の float32 配列と (82,) の bool 配列。上の 215 行は今のモデルと同じ特徴。

    下の 29 行は河のセルの表 (96, 9) を平らにして入れたもの（使っていないセルは CELL_KIND が -1）。
    """
    x, m = features(obs)
    cells, n = river_cells(_obs_state(obs))
    cells[n:, CELL_KIND] = -1
    extra = np.zeros(EXTRA_ROWS * TILES, dtype=np.float32)
    extra[:CELLS * CELL_F] = cells.reshape(-1)
    return np.concatenate([x, extra.reshape(EXTRA_ROWS, TILES)]), m


# ---------------------------------------------------------------- 部品
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class FeedForward(nn.Module):
    """ゲート付きの全結合（SwiGLU）。"""

    def __init__(self, d):
        super().__init__()
        h = int(d * 8 / 3)
        h += -h % 32
        self.gate, self.up, self.down = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """注意（自分たちどうし、または別の集まりへ）と全結合。どちらも正規化してから足し込む。bias は頭ごとの足し算。"""

    def __init__(self, d, heads, cross=False):
        super().__init__()
        self.heads, self.dh = heads, d // heads
        self.norm_q, self.norm_kv = RMSNorm(d), (RMSNorm(d) if cross else None)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.norm_ff, self.ff = RMSNorm(d), FeedForward(d)

    def forward(self, x, kv, bias):
        B, Nq, d = x.shape
        h = self.norm_q(x)
        src = h if kv is None else self.norm_kv(kv)
        split = lambda t: t.view(B, t.shape[1], self.heads, self.dh).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(split(self.q(h)), split(self.k(src)), split(self.v(src)),
                                           attn_mask=bias.to(h.dtype))
        x = x + self.o(a.transpose(1, 2).reshape(B, Nq, d))
        return x + self.ff(self.norm_ff(x))


# ---------------------------------------------------------------- 本体
N_OPP = SEATS - 1
N_READ = N_OPP * TILES                 # 他家 × 牌の種類 = 102
N_TOKENS = TILES + 1 + N_READ + N_OPP  # 手の牌 34 + 全体 1 + 読み取り 102 + 他家の席 3 = 140
T_HAND, T_GLOBAL, T_READ, T_SEAT = range(4)
AUX_OUT = 5                            # 補助の予測（最終順位 4 通り + 局の収支）。training/model.py と同じ形
DELTA_SCALE = 10000.0


def _token_tables():
    """140 トークンの牌の種類（無ければ -1）、相対の席（自分 0）、トークンの種類。"""
    kinds = torch.cat([torch.arange(TILES), torch.tensor([-1]), torch.arange(TILES).repeat(N_OPP),
                       torch.full((N_OPP,), -1)])
    seat = torch.cat([torch.zeros(TILES + 1, dtype=torch.long), torch.arange(1, SEATS).repeat_interleave(TILES),
                      torch.arange(1, SEATS)])
    typ = torch.cat([torch.full((TILES,), T_HAND), torch.tensor([T_GLOBAL]), torch.full((N_READ,), T_READ),
                     torch.full((N_OPP,), T_SEAT)])
    return kinds, seat, typ


class PxrNet(nn.Module):
    """pxr 型のモデル。forward の形は PolicyNet と同じ（x, mask, with_aux）。"""

    feature_rows = PXR_ROWS

    def __init__(self, d=96, heads=4, read_layers=2, joint_layers=3, aux=False):
        super().__init__()
        self.config = {"arch": "pxr", "d": d, "heads": heads, "read_layers": read_layers,
                       "joint_layers": joint_layers, "aux": aux}
        E = nn.Embedding
        # 手の牌トークン（今のモデルと同じ 215 の特徴を、牌の種類ごとに1トークンへ）
        self.tile_in, self.tile_kind, self.tile_class = nn.Linear(IN_CHANNELS, d), E(TILES, d), E(11, d)
        self.global_in = nn.Linear(IN_CHANNELS, d)
        # 河のセル
        self.c_kind, self.c_class, self.c_red, self.c_seat = E(TILES, d), E(11, d), E(2, d), E(SEATS, d)
        self.c_pos, self.c_ago, self.c_hand = E(POS_MAX, d), E(AGO_BUCKETS, d), E(3, d)
        self.c_flags = nn.Linear(3, d, bias=False)        # 立直宣言牌・立直の後・鳴かれた
        # 読み取りトークン（他家 × 牌の種類）と他家の席トークン
        self.r_seat, self.s_seat = E(N_OPP, d), E(N_OPP, d)
        self.null = nn.Parameter(torch.zeros(1, 1, d))      # 何も読むものが無いときの行き先
        # 読み取りの注意: トークンの牌とセルの牌の関係 × 同じ席か × 何巡前か
        self.read_blocks = nn.ModuleList(Block(d, heads, cross=True) for _ in range(read_layers))
        self.read_bias = nn.ModuleList(E(REL_BUCKETS * 2 * AGO_BUCKETS, heads) for _ in range(read_layers))
        # 全体の自己注意: 牌の関係 + 席の関係 + トークンの種類の組
        self.joint_blocks = nn.ModuleList(Block(d, heads) for _ in range(joint_layers))
        self.joint_rel = nn.ModuleList(E(REL_BUCKETS, heads) for _ in range(joint_layers))
        self.joint_seat = nn.ModuleList(E(SEATS * SEATS, heads) for _ in range(joint_layers))
        self.joint_type = nn.ModuleList(E(16, heads) for _ in range(joint_layers))
        self.norm = RMSNorm(d)
        self.discard_head, self.kan_head = nn.Linear(d, 1), nn.Linear(d, 1)
        self.global_head = nn.Linear(d, ACTIONS)
        self.aux_head = self._make_aux() if aux else None
        for name, p in self.named_parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.02)
            elif name.endswith("bias"):
                nn.init.zeros_(p)
        for emb in (*self.read_bias, *self.joint_rel, *self.joint_seat, *self.joint_type):
            nn.init.zeros_(emb.weight)                       # 最初は関係の足し算なし
        kinds, seat, typ = _token_tables()
        rel = torch.full((N_TOKENS, N_TOKENS), REL_NONE, dtype=torch.long)
        ok = (kinds[:, None] >= 0) & (kinds[None] >= 0)
        rel[ok] = REL_TABLE[kinds.clamp(min=0)[:, None], kinds.clamp(min=0)[None]][ok]
        for k, v in (("rel_table", REL_TABLE), ("ago_edges", torch.tensor(AGO_EDGES)), ("tok_rel", rel),
                     ("tok_seat", seat[:, None] * SEATS + seat[None]), ("tok_type", typ[:, None] * 4 + typ[None]),
                     ("kind_ids", torch.arange(TILES)), ("read_kind", torch.arange(TILES).repeat(N_OPP)),
                     ("read_seat", torch.arange(1, SEATS).repeat_interleave(TILES)),
                     ("opp_ids", torch.arange(N_OPP))):
            self.register_buffer(k, v, persistent=False)

    # ---- 補助の頭（training/model.py の PolicyNet と同じ使い方）
    def _make_aux(self):
        d = self.config["d"]
        return nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, AUX_OUT))

    def enable_aux(self):
        if self.aux_head is None:
            self.aux_head = self._make_aux().to(next(self.parameters()).device)
            self.config["aux"] = True

    # ---- 計算
    def _cells(self, x):
        """x の下の 29 行から (B, 96, 9) の long を取り出す。"""
        B = x.shape[0]
        flat = x[:, IN_CHANNELS:].reshape(B, -1)[:, :CELLS * CELL_F]
        return flat.round().long().view(B, CELLS, CELL_F)

    def trunk(self, x):
        """(B, 140, d) のトークン（正規化済み）。0〜33 が手の牌、34 が全体。"""
        B = x.shape[0]
        base = x[:, :IN_CHANNELS]                                         # (B, 215, 34)
        c = self._cells(x)
        valid = c[..., CELL_KIND] >= 0
        ck = c[..., CELL_KIND].clamp(min=0)
        ago = torch.bucketize(c[..., CELL_AGO].contiguous(), self.ago_edges, right=True)
        flags = c[..., [CELL_RIICHI_TILE, CELL_AFTER_RIICHI, CELL_CALLED]].float()
        cells = (self.c_kind(ck) + self.c_class(tile_class(ck)) + self.c_red(c[..., CELL_RED].clamp(0, 1))
                 + self.c_seat(c[..., CELL_SEAT].clamp(0, SEATS - 1)) + self.c_pos(c[..., CELL_POS].clamp(0, POS_MAX - 1))
                 + self.c_ago(ago) + self.c_hand(c[..., CELL_HAND].clamp(0, 2)) + self.c_flags(flags))
        cells = torch.cat([cells * valid[..., None], self.null.expand(B, 1, -1)], 1)    # (B, 97, d)

        cls = tile_class(self.kind_ids)
        hand = self.tile_in(base.transpose(1, 2)) + self.tile_kind(self.kind_ids) + self.tile_class(cls)
        glob = self.global_in(base.mean(-1))[:, None]
        # 読み取りトークンは「その牌の手の側の情報」から始める（その牌が何枚見えているかなど）
        read = hand[:, self.read_kind] + self.r_seat(self.read_seat - 1)
        seats = self.s_seat(self.opp_ids)[None].expand(B, -1, -1)
        q = torch.cat([read, seats], 1)                                   # (B, 105, d)

        # 読み取りの bias: (105 トークン, 97 キー)
        q_kind = torch.cat([self.read_kind, torch.full((N_OPP,), -1, device=x.device)])
        q_seat = torch.cat([self.read_seat, torch.arange(1, SEATS, device=x.device)])
        rel = torch.where(q_kind[None, :, None] >= 0,
                          self.rel_table[q_kind.clamp(min=0)][:, ck].permute(1, 0, 2), REL_NONE)  # (B, 105, 96)
        same = (q_seat[None, :, None] == c[..., CELL_SEAT][:, None, :]).long()
        idx = (rel * 2 + same) * AGO_BUCKETS + ago[:, None, :]
        pad = torch.zeros(B, q.shape[1], 1, dtype=torch.long, device=x.device)
        idx = torch.cat([idx, pad], 2)
        mask = torch.cat([~valid, torch.zeros(B, 1, dtype=torch.bool, device=x.device)], 1)[:, None, None]
        for blk, emb in zip(self.read_blocks, self.read_bias):
            bias = emb(idx).permute(0, 3, 1, 2)                           # (B, heads, 105, 97)
            bias = bias.masked_fill(mask, NEG)
            q = blk(q, cells, bias)

        z = torch.cat([hand, glob, q], 1)                                 # (B, 140, d)
        for blk, er, es, et in zip(self.joint_blocks, self.joint_rel, self.joint_seat, self.joint_type):
            bias = (er(self.tok_rel) + es(self.tok_seat) + et(self.tok_type)).permute(2, 0, 1)[None]
            z = blk(z, None, bias.expand(B, -1, -1, -1))
        return self.norm(z)

    def forward(self, x, mask=None, with_aux=False):
        """x: (B, 244, 34) float、mask: (B, 82) bool。with_aux=True なら (手, 順位のロジット, 局の収支) を返す。"""
        z = self.trunk(x)
        tiles, g = z[:, :TILES], z[:, TILES]
        logits = self.global_head(g)
        logits = logits.index_add(1, self.kind_ids, self.discard_head(tiles).squeeze(-1))       # 0〜33 打牌
        logits = logits.index_add(1, self.kind_ids + 42, self.kan_head(tiles).squeeze(-1))      # 42〜75 槓
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        if not with_aux:
            return logits
        if self.aux_head is None:
            raise ValueError("このモデルには補助の頭がありません（--aux で学習したモデルだけ）")
        a = self.aux_head(g)
        return logits, a[:, :4], a[:, 4]
