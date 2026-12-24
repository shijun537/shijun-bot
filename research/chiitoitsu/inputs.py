"""入力（encode_extended の 215×34）の向聴数まわりのチャンネルを、通常の手だけで計算し直す（計画 13.2 の (b′)）。

riichienv の入力の作りは版で変わりうるので、チャンネルの位置は決め打ちしない。
probe_channels.py が PC の riichienv で「どのチャンネルがどの量か」を牌譜の場面から確かめて channel_map.json に書き、
ここではその地図に従って、同じ量を「通常の手だけ」で計算した値に入れ替える。

量の計算は、riichienv と同じく見えている牌を考えない「理論の枚数」（4 − 自分の手）で数える。
名前の末尾 _all は3つの形の最小（riichienv と同じ）、_reg は通常の手だけ。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.routes import all_shanten, regular_shanten  # noqa: E402

N = 34
NORMS = (1, 4, 8, 13, 14, 34, 80, 136)


def _sh(counts, form):
    return all_shanten(counts) if form == "all" else regular_shanten(counts)


def _ukeire(h13, form, minus_discard=None, visible=None):
    """13枚の手で、引くと向聴数が下がる牌の (残り枚数の合計, 種類数)。visible を渡すと見えている牌も引く。"""
    base = _sh(h13, form)
    total = kinds = 0
    for t in range(N):
        left = 4 - h13[t] - (1 if t == minus_discard else 0) - (visible[t] if visible else 0)
        if left <= 0:
            continue
        h13[t] += 1
        if _sh(h13, form) < base:
            total += left
            kinds += 1
        h13[t] -= 1
    return total, kinds


def marker_of(dora):
    """ドラの牌からドラ表示牌を出す（dora_of の逆）。"""
    if dora < 27:
        base = dora - dora % 9
        return base + (dora % 9 - 1) % 9
    if dora < 31:
        return 27 + (dora - 27 - 1) % 4
    return 31 + (dora - 31 - 1) % 3


def quantities(hand14, visible=None, dora=None):
    """14枚（副露なし）の手から、入力に入っていそうな量を形ごとに出す。

    visible（河・副露・ドラ表示牌の枚数34個）を渡すと、見えている牌を引いた受け入れも「_vis」付きの名前で足す。
    数え方の違いを見分けるため、次の版も足す（段2.5 の v4、12/24 22:05）:
      _visnd  打った牌を見えている牌に足さない
      _visnm  ドラ表示牌を見えている牌に数えない（dora を渡したときだけ）
      _visnmnd 両方
    返り値: {"scalar": {名前: 値}, "tile": {名前: [34個]}}
    """
    out_s, out_t = {}, {}
    if visible is not None:
        vis = [max(0, min(v, 4 - h)) for v, h in zip(visible, hand14)]
        variants = [("_vis", vis, True), ("_visnd", vis, False)]
        if dora:
            nm = list(vis)
            for d in dora:
                m = marker_of(d)
                nm[m] = max(0, nm[m] - 1)
            variants += [("_visnm", nm, True), ("_visnmnd", nm, False)]
        for form in ("all", "reg"):
            for suffix, vv, minus in variants:
                per = {}
                for t in range(N):
                    if hand14[t] == 0:
                        continue
                    h13 = list(hand14)
                    h13[t] -= 1
                    per[t] = (_sh(h13, form),) + _ukeire(h13, form, minus_discard=t if minus else None, visible=vv)
                smin = min(v[0] for v in per.values())
                keep = [t for t, v in per.items() if v[0] == smin]
                out_s[f"uk_best_{form}{suffix}"] = max(per[t][1] for t in keep)
                out_s[f"kinds_best_{form}{suffix}"] = max(per[t][2] for t in keep)
                out_t[f"uk_after_{form}{suffix}"] = [float(per[t][1]) if t in per else 0.0 for t in range(N)]
    for form in ("all", "reg"):
        sh14 = _sh(hand14, form)
        per = {}
        for t in range(N):
            if hand14[t] == 0:
                continue
            h13 = list(hand14)
            h13[t] -= 1
            s = _sh(h13, form)
            u, kd = _ukeire(h13, form)
            ud, kdd = _ukeire(h13, form, minus_discard=t)
            per[t] = (s, u, kd, ud, kdd)
        smin = min(v[0] for v in per.values())
        keep = [t for t, v in per.items() if v[0] == smin]
        best = max(keep, key=lambda t: (per[t][1], -t))
        nk = len(per)
        out_s[f"sh14_{form}"] = sh14
        out_s[f"sh13min_{form}"] = smin
        out_s[f"uk_best_{form}"] = per[best][1]
        out_s[f"kinds_best_{form}"] = per[best][2]
        out_s[f"ukd_best_{form}"] = max(per[t][3] for t in keep)
        out_s[f"n_keep_{form}"] = len(keep)
        out_s[f"n_incr_{form}"] = nk - len(keep)
        out_s[f"frac_keep_{form}"] = len(keep) / nk
        out_s[f"frac_incr_{form}"] = (nk - len(keep)) / nk
        n_tiles = sum(hand14)                                  # 枚数で数える版（同じ牌が2枚なら2と数える）
        nkt = sum(hand14[t] for t in keep)
        out_s[f"n_keep_tiles_{form}"] = nkt
        out_s[f"n_incr_tiles_{form}"] = n_tiles - nkt
        out_s[f"frac_keep_tiles_{form}"] = nkt / n_tiles
        out_s[f"frac_incr_tiles_{form}"] = (n_tiles - nkt) / n_tiles
        out_t[f"keep_{form}"] = [1.0 if t in per and per[t][0] == smin else 0.0 for t in range(N)]
        out_t[f"incr_{form}"] = [1.0 if t in per and per[t][0] > smin else 0.0 for t in range(N)]
        out_t[f"keep_count_{form}"] = [float(hand14[t]) if t in per and per[t][0] == smin else 0.0 for t in range(N)]
        out_t[f"incr_count_{form}"] = [float(hand14[t]) if t in per and per[t][0] > smin else 0.0 for t in range(N)]
        out_t[f"sh_diff_{form}"] = [float(per[t][0] - smin) if t in per else 0.0 for t in range(N)]
        out_t[f"sh_after_{form}"] = [float(per[t][0]) if t in per else 0.0 for t in range(N)]
        out_t[f"uk_after_{form}"] = [float(per[t][1]) if t in per else 0.0 for t in range(N)]
        out_t[f"effective_{form}"] = _effective_mask(hand14, best, form)
    out_s["n_kinds"] = len([c for c in hand14 if c])
    return {"scalar": out_s, "tile": out_t}


def _effective_mask(hand14, best, form):
    """最善の打牌のあとの有効牌の印（34マス）。"""
    h13 = list(hand14)
    h13[best] -= 1
    base = _sh(h13, form)
    m = []
    for t in range(N):
        if h13[t] >= 4:
            m.append(0.0)
            continue
        h13[t] += 1
        m.append(1.0 if _sh(h13, form) < base else 0.0)
        h13[t] -= 1
    return m


def candidates(q):
    """チャンネルと突き合わせる候補: (名前, 34個の値)。スカラーは割る数ごとに34マスへ広げる。"""
    for name, v in q["scalar"].items():
        for d in NORMS:
            yield f"{name}/{d}", [v / d] * N
    for name, vec in q["tile"].items():
        yield name, list(vec)
        yield f"{name}/8", [x / 8 for x in vec]


def reg_version(name):
    """_all の量に当たる _reg の量の名前（形に関係しない量は None）。"""
    return name.replace("_all", "_reg") if "_all" in name else None


def value_of(q, name):
    """候補の名前から 34 個の値を作る（candidates と同じ名前の付け方）。"""
    base, _, d = name.partition("/")
    d = float(d) if d else 1.0
    if base in q["scalar"]:
        return [q["scalar"][base] / d] * N
    return [x / d for x in q["tile"][base]]


def rewrite(x, hand14, channel_map, visible=None, dora=None):
    """x（215×34 の numpy 配列）の写しで、地図の _all の量のチャンネルを _reg の値に入れ替えたものを返す。"""
    import numpy as np
    q = quantities(hand14, visible if any("_vis" in r["quantity"] for r in channel_map["channels"]) else None, dora)
    y = np.array(x, dtype=np.float32, copy=True)
    for row in channel_map["channels"]:
        reg = reg_version(row["quantity"])
        if reg is None:
            continue
        new = np.asarray(value_of(q, reg), dtype=np.float32)
        if row.get("mode", "replace") == "delta":
            # 式が riichienv と全部の場面では合わないチャンネル: 「通常の手だけ − 3つの形の最小」の差だけを足す。
            # 形で値が変わらない場面では何も変えず、形が違う場面（式が合うと確かめた場面）でだけ動く。
            new = y[row["ch"], :] + new - np.asarray(value_of(q, row["quantity"]), dtype=np.float32)
        y[row["ch"], :] = new
    return y
