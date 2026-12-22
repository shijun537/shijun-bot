"""自己対戦を速くする2つの仕組み（どちらも設定で選び、既定では使わない）。

1. 相手をまとめて1回で計算する（設定 batched_opponents）
   牌譜モデルの相手と過去の自分は、今は版ごとに別のプレイヤーで、1周（全卓を1手ずつ進める）ごとに版の数だけ
   GPU を呼んでいた。ここでは、版ごとの重みを1本の配列に積んでおき、判断ごとにその版の重みを取り出して、
   畳み込みと全結合を bmm（まとめた行列の掛け算）で1回に計算する。
   打つ相手（版の選び方）と、その相手の手の確率は今と同じ。変わるのは、確率で手を選ぶときの乱数の引き方
   （版ごとに別々に引いていたのを、まとめて1回で引く）と、小数の丸めのわずかな違いだけ。

2. CUDA グラフ（設定 cuda_graphs、GPU のときだけ）
   前向きの計算（小さな GPU の計算が約110個）を、判断の数ごとに1度だけ記録しておき、以後は再生1回で起動する。
   計算そのものは同じなので、出力も手も変わらない。記録は判断の数ごとに1つずつ作る（数をそろえて余りを
   空の行で埋めると、まとめた相手の計算が判断の数だけ重くなり、効かなくなるため）。
   重みは記録の中から同じ場所を読むので、学習で重みが書き換わっても（Adam はその場で書き換える）記録し直さない。

training.model.PolicyNet の形（stem の畳み込み・ResBlock・GroupNorm・head）だけを受け付ける。
ほかの形のモデルなら StackedPolicy.supports() が False を返し、自己対戦は今の道で動く。
"""

import torch
import torch.nn.functional as F

from selfplay.players import batch_features, pick

MAX_CHUNK = 16   # まとめた相手の計算を、この判断の数ずつに分ける（重みの取り出しが 1判断 約25MB のため。
                 # 16 なら一時の塊は約0.4GB。1周の判断はふつう約7個で、16 を超えるのはまれ）


class StackedPolicy:
    """版ごとの PolicyNet の重みを (版の数, パラメータの数) の1本の配列に積み、判断ごとに別の版で計算する。"""

    def __init__(self, template, capacity, device):
        if not self.supports(template):
            raise ValueError("StackedPolicy は training.model.PolicyNet の形だけを受け付けます")
        self.cfg = dict(template.config)
        self.names, self.shapes, self.offsets = [], [], []
        off = 0
        for name, p in template.state_dict().items():
            if name.startswith("aux_head"):   # 補助の頭は打つ手に使わない
                continue
            self.names.append(name)
            self.shapes.append(tuple(p.shape))
            self.offsets.append(off)
            off += p.numel()
        self.size = off
        self.capacity = capacity
        self.device = device
        self.flat = torch.zeros(capacity, off, device=device)
        self.blocks = self.cfg["blocks"]
        ch = self.cfg["channels"]
        self.groups = 8 if ch % 8 == 0 else 1   # training/model.py の ResBlock と同じ

    @staticmethod
    def supports(model):
        return (type(model).__name__ == "PolicyNet" and type(model).__module__ == "training.model"
                and all(hasattr(model, a) for a in ("stem", "blocks", "head", "config")))

    @torch.no_grad()
    def set_slot(self, slot, model):
        """slot 番目に model の重みを写す（置き場はその場で上書きするので、CUDA グラフの記録はそのまま使える）。"""
        sd = model.state_dict()
        if [tuple(sd[n].shape) if n in sd else None for n in self.names] != self.shapes:
            raise ValueError("積んである版と形が違うモデルです")
        self.flat[slot].copy_(torch.cat([sd[n].reshape(-1).to(self.flat.device, torch.float32) for n in self.names]))

    def forward(self, x, mask, ver):
        """x: (B, 215, 34) float、mask: (B, 82) bool、ver: (B,) long（判断ごとの版の置き場の番号）。"""
        if x.shape[0] <= MAX_CHUNK:
            return self._forward(x, mask, ver)
        return torch.cat([self._forward(x[s:s + MAX_CHUNK], mask[s:s + MAX_CHUNK], ver[s:s + MAX_CHUNK])
                          for s in range(0, x.shape[0], MAX_CHUNK)])

    def _params(self, ver):
        w = self.flat.index_select(0, ver)    # 1回だけ取り出す (B, P)
        b = w.shape[0]
        return {n: w[:, o:o + _numel(s)].reshape(b, *s) for n, s, o in zip(self.names, self.shapes, self.offsets)}

    @staticmethod
    def _conv(h, w, bias=None):
        """h: (B, Cin, T)、w: (B, Cout, Cin, 3)。y[o, t] = Σ w[o, c, j] · h_pad[c, t + j]（Conv1d、padding 1）を bmm で。"""
        b, cin, t = h.shape
        hp = F.pad(h, (1, 1))
        x = torch.stack([hp[:, :, 0:t], hp[:, :, 1:t + 1], hp[:, :, 2:t + 2]], dim=2).reshape(b, cin * 3, t)
        y = torch.bmm(w.reshape(b, w.shape[1], cin * 3), x)
        return y if bias is None else y + bias[:, :, None]

    def _gn(self, h, gamma, beta):
        return torch.addcmul(beta[:, :, None], F.group_norm(h, self.groups), gamma[:, :, None])

    def _forward(self, x, mask, ver):
        p = self._params(ver)
        h = F.silu(self._conv(x, p["stem.0.weight"], p["stem.0.bias"]))
        for i in range(self.blocks):
            k = f"blocks.{i}.body."
            y = F.silu(self._gn(self._conv(h, p[k + "0.weight"]), p[k + "1.weight"], p[k + "1.bias"]))
            y = self._gn(self._conv(y, p[k + "3.weight"]), p[k + "4.weight"], p[k + "4.bias"])
            h = F.silu(h + y)
        z = h.flatten(1)                      # (B, C*34)。PolicyNet の Flatten と同じ並び
        z = F.silu(torch.bmm(p["head.1.weight"], z[:, :, None]).squeeze(-1) + p["head.1.bias"])
        logits = torch.bmm(p["head.3.weight"], z[:, :, None]).squeeze(-1) + p["head.3.bias"]
        return logits.masked_fill(~mask, -1e9)


def _numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


class SnapshotSlots:
    """過去の自分の版を、StackedPolicy の置き場（first_slot から window 個）に順に積む。古いものから上書きする。"""

    def __init__(self, stacked, adapter, device, first_slot, window):
        self.stacked, self.adapter, self.device = stacked, adapter, device
        self.first, self.window = first_slot, window
        self.slot_of_path, self.path_of_slot = {}, {}
        self.count = 0

    def add(self, path):
        path = str(path)
        if path in self.slot_of_path:
            return self.slot_of_path[path]
        slot = self.first + self.count % self.window
        self.count += 1
        old = self.path_of_slot.pop(slot, None)
        if old is not None:
            self.slot_of_path.pop(old, None)
        model, _ = self.adapter.load(path, self.device)
        self.stacked.set_slot(slot, model)
        del model
        self.slot_of_path[path], self.path_of_slot[slot] = slot, path
        return slot

    def slot(self, path):
        """path の置き場の番号。積んでいなければ（同じパスが窓に2度並んだときなど）、ここで積む。"""
        path = str(path)
        if path not in self.slot_of_path:
            return self.add(path)
        return self.slot_of_path[path]


class StackedOpponentPlayer:
    """まとめた相手のプレイヤー。どの卓のどの席にどの版が座っているかを assign() で覚え、判断をまとめて1回で計算する。

    手の選び方は ModelPlayer と同じ（合法手が1つだけなら計算しない、greedy なら最善手、そうでなければ確率で選ぶ、
    番号を手に直すのは pick）。
    """

    def __init__(self, name, stacked, adapter, device="cpu", greedy=False):
        self.name, self.stacked, self.adapter, self.device, self.greedy = name, stacked, adapter, device, greedy
        self.version_of = {}    # (対局の番号, 席) → 置き場の番号
        self.runner = None      # CUDA グラフ（GraphRunner）。None なら毎回そのまま計算する
        self.fallbacks = 0
        self.decisions = 0      # モデルで選んだ判断の数（1回ごとに reset で 0 に戻す）
        self.decisions_by_slot = {}

    def reset(self):
        self.version_of.clear()
        self.decisions = 0
        self.decisions_by_slot = {}

    def assign(self, gid, seat, slot):
        self.version_of[(gid, seat)] = slot

    @torch.no_grad()
    def act_batch(self, items):
        out, todo = [None] * len(items), []
        for i, (_, _, o) in enumerate(items):
            legal = o.legal_actions()
            if len(legal) == 1:
                out[i] = legal[0]
            else:
                todo.append(i)
        if todo:
            x, m = batch_features(self.adapter, [items[i][2] for i in todo])
            slots = [self.version_of[(items[i][0], items[i][1])] for i in todo]
            xt = torch.from_numpy(x).float().to(self.device)
            mt = torch.from_numpy(m).to(self.device)
            vt = torch.tensor(slots, dtype=torch.long).to(self.device)
            if self.runner is not None:
                logits = self.runner(xt, mt, vt)[0]
            else:
                logits = self.stacked.forward(xt, mt, vt)
            idx = logits.argmax(1) if self.greedy else torch.distributions.Categorical(logits=logits.float()).sample()
            for i, a in zip(todo, idx.tolist()):
                out[i] = pick(items[i][2], int(a), self)
            self.decisions += len(todo)
            for s in slots:
                self.decisions_by_slot[s] = self.decisions_by_slot.get(s, 0) + 1
        return out


class GraphRunner:
    """fn(*入力) を、判断の数（入力の1つ目の長さ）ごとに CUDA グラフに記録して再生する。

    - 判断の数が max_n より多いときと、記録に失敗したあとは、そのまま fn を呼ぶ。
    - 記録どうしで GPU のメモリの置き場（pool）を共有する。再生の出力はすぐに写して返すので、
      ほかの記録の再生で上書きされても困らない。
    - prewarm() で、走り出しに判断の数の大きい順に全部を記録しておく。先に最大の塊を取れば、あとの記録は
      その中で済み、置き場はいちばん大きい記録1つ分で止まる（初めて出た順に記録すると、より大きい判断の数が
      出るたびに新しい塊が足され、置き場が育って返らない）。
    - 入力は記録のときの決まった置き場に copy_ で書き込む。fn が読む重みも決まった場所にあること（その場で書き換えるのはよい）。
    """

    def __init__(self, fn, max_n, label="", warmup=2):
        self.fn, self.max_n, self.label, self.warmup = fn, max_n, label, warmup
        self.graphs = {}
        self.pool = None
        self.failed = None
        self.replays = 0

    def __call__(self, *inputs):
        n = inputs[0].shape[0]
        if self.failed is not None or n > self.max_n:
            out = self.fn(*inputs)
            return out if isinstance(out, tuple) else (out,)
        entry = self.graphs.get(n)
        if entry is None:
            try:
                entry = self._capture(inputs)
            except Exception as e:   # noqa: BLE001 記録できない環境では、そのまま計算する
                self.failed = f"{type(e).__name__}: {e}"
                print(f"注意: CUDA グラフの記録に失敗したので、{self.label}は毎回そのまま計算します（{self.failed}）")
                out = self.fn(*inputs)
                return out if isinstance(out, tuple) else (out,)
            self.graphs[n] = entry
        graph, static_in, static_out = entry
        for s, x in zip(static_in, inputs):
            s.copy_(x)
        graph.replay()
        self.replays += 1
        return tuple(o.clone() for o in static_out)

    def prewarm(self, make_inputs, sizes=None):
        """判断の数 sizes（既定は 1〜max_n）を、大きい順に記録する。make_inputs(n) は記録に使う入力（中身は何でもよい）。"""
        sizes = sorted(set(sizes or range(1, self.max_n + 1)), reverse=True)
        for n in sizes:
            if self.failed is not None:
                return
            if n in self.graphs or n > self.max_n:
                continue
            try:
                self.graphs[n] = self._capture(make_inputs(n))
            except Exception as e:   # noqa: BLE001
                self.failed = f"{type(e).__name__}: {e}"
                print(f"注意: CUDA グラフの記録に失敗したので、{self.label}は毎回そのまま計算します（{self.failed}）")

    def _capture(self, inputs):
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        static_in = [x.clone() for x in inputs]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(self.warmup):
                self.fn(*static_in)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            out = self.fn(*static_in)
        out = out if isinstance(out, tuple) else (out,)
        return graph, static_in, out
