"""tileeff（牌効率の計算）のテスト。

  python tests/test_tileeff.py

numpy だけあれば動きます。riichienv が入っていれば、その向聴数とも突き合わせます。
"""
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tileeff import (IMPOSSIBLE, Analyzer, analyze, best_discards, counts_from_mjai, counts_to_str,  # noqa: E402
                     estimate_speed, parse_hand, shanten, shanten_detail, to_counts, ukeire)
from tileeff.tiles import TERMINALS_HONORS  # noqa: E402


# ---------------------------------------------------------------------------
# 和了判定（向聴数の計算とは別のやり方で書いたもの。検算に使う）
# ---------------------------------------------------------------------------

def _melds_only(c, start=0):
    """c が面子だけに分けられるか（再帰で左から取る）。"""
    i = start
    while i < 34 and c[i] == 0:
        i += 1
    if i == 34:
        return True
    if c[i] >= 3:
        c[i] -= 3
        ok = _melds_only(c, i)
        c[i] += 3
        if ok:
            return True
    if i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
        c[i] -= 1
        c[i + 1] -= 1
        c[i + 2] -= 1
        ok = _melds_only(c, i)
        c[i] += 1
        c[i + 1] += 1
        c[i + 2] += 1
        if ok:
            return True
    return False


def is_agari(c, melds=0, forms_all=True):
    c = list(c)
    for p in range(34):
        if c[p] >= 2:
            c[p] -= 2
            ok = _melds_only(c)
            c[p] += 2
            if ok:
                return True
    if forms_all and melds == 0:
        if sum(1 for x in c if x == 2) == 7:
            return True
        if all(c[t] >= 1 for t in TERMINALS_HONORS) and sum(c[t] for t in TERMINALS_HONORS) == 14:
            return True
    return False


# ---------------------------------------------------------------------------


def test_known_hands():
    cases = [
        ("123m456p789s1122z", 0, {"regular": 0}),
        ("123m456p789s11222z", -1, {"regular": -1}),
        ("19m19p19s1234567z", 0, {"regular": 8, "chiitoitsu": 6, "kokushi": 0}),
        ("19m19p19s12345677z", -1, {"kokushi": -1}),
        ("113355m77p99p1122z", -1, {"chiitoitsu": -1, "regular": 3}),
        ("234567m23p456s99s", 0, {"regular": 0}),
        # 4枚使いの牌は対子2つと数えない（七対子）
        ("1111m2233p4455s6z", 2, {"chiitoitsu": 2}),
        # 1mを4枚持っているので1m単騎は待てない（荒方式だと0と出てしまう形）
        ("1111m123p456p789s", 1, {"regular": 1}),
    ]
    for text, expect, parts in cases:
        c = parse_hand(text)
        got = shanten(c)
        assert got == expect, f"{text}: 向聴数 {got}（期待 {expect}）"
        detail = shanten_detail(c)
        for k, v in parts.items():
            assert detail[k] == v, f"{text}: {k} が {detail[k]}（期待 {v}）"


def test_melds():
    # 1副露: 123m 456p 78s 11z（10枚）→ 6s-9s 待ち
    c = parse_hand("123m456p78s11z")
    assert shanten(c, melds=1) == 0
    uk = ukeire(c, melds=1)
    assert uk.names() == ["6s", "9s"] and uk.total == 8, uk
    assert shanten_detail(c, melds=1)["chiitoitsu"] is None
    # 4副露の裸単騎
    c = parse_hand("5z")
    assert shanten(c, melds=4) == 0
    assert ukeire(c, melds=4).total == 3
    try:
        shanten(parse_hand("123m"), melds=0)
    except ValueError:
        pass
    else:
        raise AssertionError("枚数が合わない手は ValueError にする")


def test_ukeire_counts():
    c = parse_hand("234567m23p456s99s")
    uk = ukeire(c)
    assert uk.names() == ["1p", "4p"] and uk.total == 8, uk
    vis = [0] * 34
    vis[9] = 2       # 1p が2枚見えている
    uk = ukeire(c, visible=vis)
    assert uk.tiles == {9: 2, 12: 4} and uk.total == 6, uk
    # 国士の13面待ち
    uk = ukeire(parse_hand("19m19p19s1234567z"))
    assert uk.kinds == 13 and uk.total == 39, uk
    # 嵌張
    uk = ukeire(parse_hand("234567m13p456s99s"))
    assert uk.names() == ["2p"] and uk.total == 4, uk


def test_visible_and_strict():
    c = parse_hand("234567m23p456s99s")
    vis = [0] * 34
    vis[9] = 4
    vis[12] = 4
    uk = ukeire(c, visible=vis)
    assert uk.kinds == 2 and uk.total == 0, "見えている牌は0枚として残す"
    # 待ちが全部見えているので、見えている牌を考えると形式テンパイではない
    assert shanten(c) == 0
    assert shanten(c, visible=vis) == 1
    # どの形も作れない（么九牌の1種が全部見えている）国士
    vis = [0] * 34
    vis[0] = 4
    assert shanten_detail(parse_hand("9m19p19s1234567z2z"), visible=vis)["kokushi"] == IMPOSSIBLE
    try:
        ukeire(parse_hand("1111m123p456p789s"), visible=[1] + [0] * 33)
    except ValueError:
        pass
    else:
        raise AssertionError("手牌と見えている牌で5枚になるときは ValueError にする")


def test_analyze_discards():
    # 1p を切ると 1p-4p 待ち。切った 1p は河に出るので残り3枚
    opts = analyze(parse_hand("234567m123p456s99s"))
    by = {o.name: o for o in opts}
    assert by["1p"].shanten == 0 and by["1p"].ukeire.tiles == {9: 3, 12: 4}
    assert by["1p"].wait_theoretical == 8  # 理論枚数は河を引かない
    # 一番良い打牌は 4m-7m 側を崩さないもの
    assert opts[0].shanten == 0


def test_two_step():
    # 23m 45p 678s 123s 11z ＋ 9m 9p。9m か 9p を切ると、どの有効牌でも両面テンパイ
    opts = analyze(parse_hand("239m459p123678s11z"), depth=2)
    best = best_discards(opts)
    assert best == [8, 17], [opts[0].to_dict()]
    o = opts[0]
    assert o.shanten == 1 and o.ukeire.total == 16
    assert o.good_shape_rate == 1.0, o.to_dict()
    assert o.next_ukeire is not None and o.next_ukeire > 0
    # 嵌張（13m）と辺張（89p）の1向聴: どちらを引いても愚形テンパイなので良形率0
    opts = analyze(parse_hand("13m89p123678s1157z"), depth=2)
    o = {x.name: x for x in opts}["5z"]
    assert o.shanten == 1 and o.ukeire.names() == ["2m", "7p"] and o.ukeire.total == 8, o.to_dict()
    assert o.good_shape_rate == 0.0 and o.next_ukeire == 4.0, o.to_dict()


def test_mjai():
    c = counts_from_mjai(["5mr", "5m", "E", "P", "C", "1s", "?"])
    assert counts_to_str(c) == "55m1s157z", counts_to_str(c)


def _random_hands(rng, n, size):
    wall = [t for t in range(34) for _ in range(4)]
    for _ in range(n):
        rng.shuffle(wall)
        yield to_counts(wall[:size])


def _near_complete(rng, n):
    """和了形を作ってから数枚入れ替えた手（向聴数の小さい手も確かめるため）。"""
    out = []
    while len(out) < n:
        c = [0] * 34
        ok = True
        for _ in range(4):
            if rng.random() < 0.5:
                s = rng.randrange(3)
                k = rng.randrange(7)
                for d in range(3):
                    c[s * 9 + k + d] += 1
            else:
                c[rng.randrange(34)] += 3
        c[rng.randrange(34)] += 2
        if max(c) > 4:
            continue
        for _ in range(rng.randrange(4)):
            have = [t for t in range(34) if c[t]]
            c[rng.choice(have)] -= 1
            free = [t for t in range(34) if c[t] < 4]
            c[rng.choice(free)] += 1
        if ok and max(c) <= 4:
            out.append(c)
    return out


def test_definition_consistency():
    """向聴数が定義どおりかを、別に書いた和了判定で確かめる。

    14枚: 向聴数 −1 ⇔ 和了形。そうでなければ 向聴数 = 1 + min(1枚切って1枚引いた手の向聴数)
    13枚: 向聴数 = 1 + min(1枚引いた手の向聴数)
    この2つで向聴数（置換数 − 1）はただ1通りに決まります。
    """
    rng = random.Random(20261220)
    hands14 = list(_random_hands(rng, 60, 14)) + _near_complete(rng, 120)
    for c in hands14:
        s = shanten(c)
        assert (s == -1) == is_agari(c), f"{counts_to_str(c)}: 和了判定と合わない（{s}）"
        if s == -1:
            continue
        best = 99
        for d in range(34):
            if not c[d]:
                continue
            c[d] -= 1
            for t in range(34):
                if t == d or c[t] >= 4:
                    continue
                c[t] += 1
                v = shanten(c)
                c[t] -= 1
                best = min(best, v)
            c[d] += 1
        assert s == best + 1, f"{counts_to_str(c)}: {s} と 1+{best} が合わない"
    for c in list(_random_hands(rng, 60, 13)):
        s = shanten(c)
        best = 99
        for t in range(34):
            if c[t] < 4:
                c[t] += 1
                best = min(best, shanten(c))
                c[t] -= 1
        assert s == best + 1, f"{counts_to_str(c)}: {s} と 1+{best} が合わない"


def test_against_riichienv():
    try:
        import riichienv
    except ImportError:
        print("  riichienv が無いので突き合わせは飛ばします")
        return
    rng = random.Random(7)
    n = 0
    for c in _random_hands(rng, 1000, 13):
        ids = [t * 4 + k for t in range(34) for k in range(c[t])]
        a = shanten(c)
        b = riichienv.calculate_shanten(ids)
        assert a == b, f"{counts_to_str(c)}: tileeff {a} / riichienv {b}"
        n += 1
    print(f"  riichienv と {n} 手で一致")


def test_speed_estimate():
    est = estimate_speed(parse_hand("234567m23p456s99s"), draws=6, trials=40, seed=1)
    assert est.tenpai_rate == 1.0 and 0.0 < est.win_rate < 1.0, est
    est = estimate_speed(parse_hand("19m19p19s1234567z"), draws=3, trials=20, seed=1)
    assert est.tenpai_rate == 1.0


def _win_ref(hand13, r, vis, root, melds=0):
    """k枚以内の和了確率を、枝刈りも覚え書きもせずに数え直す（検算用）。"""
    from tileeff.shanten import fast_shanten
    left = [max(0, 4 - hand13[t] - vis[t] - (t == root)) for t in range(34)]
    n = sum(left)
    if r == 0 or n == 0:
        return 0.0
    total = 0.0
    for t in range(34):
        if left[t] == 0:
            continue
        hand13[t] += 1
        if fast_shanten(hand13, melds, True) < 0:
            total += left[t]
        else:
            best = 0.0
            for d in range(34):
                if hand13[d] == 0:
                    continue
                hand13[d] -= 1
                best = max(best, _win_ref(hand13, r - 1, vis, root, melds))
                hand13[d] += 1
            total += left[t] * best
        hand13[t] -= 1
    return total / n


def test_win_prob():
    # テンパイで寄り道なし（k=1）なら、和了確率 = 受け入れ枚数 / 見えていない牌の枚数
    hand = parse_hand("123m456p789s1177z5z")   # 14枚、5z を切ると 1z・7z のシャンポン待ち
    vis = [0] * 34
    vis[0] = 2
    opts = analyze(hand, visible=vis, win_extra=0)
    for o in opts:
        if o.shanten == 0:
            n = 136 - 13 - sum(vis) - 1
            assert abs(o.win_prob - o.ukeire.total / n) < 1e-12, (o.to_dict(), n)
        else:
            assert o.win_prob == 0.0
    assert best_discards(opts, key="win") == best_discards(opts)
    # 枝刈りと覚え書きをした計算が、素直に数え直した値と一致する（テンパイと1向聴、寄り道0と1）
    rng = random.Random(11)
    for h in _near_complete(rng, 3):
        if sum(h) != 14:
            continue
        an = Analyzer(0, [0] * 34)
        for extra in (0, 1):
            k = an.win_horizon(h, extra)
            if k > 2:
                continue
            probs = an.win_probs(h, extra)
            for d, p in probs.items():
                h[d] -= 1
                ref = _win_ref(h, k, [0] * 34, d)
                h[d] += 1
                assert abs(p - ref) < 1e-12, (counts_to_str(h), d, extra, p, ref)
                assert 0.0 <= p <= 1.0
        # 寄り道を1枚許すと、確率は下がらない
        p0, p1 = an.win_probs(h, 0), an.win_probs(h, 1)
        assert all(p1[d] >= p0[d] - 1e-12 for d in p0)
    # win_extra を付けても、受け入れの結果と並び順は変わらない
    for h in _random_hands(random.Random(5), 10, 14):
        a = [o.to_dict() for o in analyze(h)]
        b = [o.to_dict() for o in analyze(h, win_extra=0)]
        for x, y in zip(a, b):
            y.pop("win_prob")
            x.pop("win_prob")
        assert a == b


def bench():
    rng = random.Random(3)
    hands = list(_random_hands(rng, 300, 14))
    for h in hands:
        analyze(h)
    t = time.perf_counter()
    for h in hands:
        analyze(h)
    per = (time.perf_counter() - t) / len(hands)
    print(f"  14枚の手の打牌ごとの受け入れ: 1手あたり {per * 1000:.1f} ミリ秒（約 {1 / per:.0f} 局面/秒）")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        t = time.perf_counter()
        fn()
        print(f"ok {fn.__name__} ({time.perf_counter() - t:.1f}秒)")
    bench()
    print(f"全 {len(tests)} 件 OK")


if __name__ == "__main__":
    main()
