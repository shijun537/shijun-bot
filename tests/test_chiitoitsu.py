"""research/chiitoitsu（七対子の癖の測り）のテスト。riichienv も torch も使いません。

  python tests/test_chiitoitsu.py
"""

import gzip
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.chiitoitsu import analyze, bench, routes, sample  # noqa: E402
from research.chiitoitsu.inputs import quantities, reg_version, value_of  # noqa: E402
from research.chiitoitsu.positions import positions_in_game  # noqa: E402
from tileeff import shanten  # noqa: E402
from tileeff.tiles import parse_hand, tile_to_mjai  # noqa: E402


def test_shanten_forms():
    rnd = random.Random(1)
    for _ in range(300):
        tiles = rnd.sample(range(136), 14)
        c = [0] * 34
        for t in tiles:
            c[t // 4] += 1
        assert routes.all_shanten(c) == shanten(c, forms="all")
        assert routes.regular_shanten(c) == shanten(c, forms="regular")
    h = parse_hand("1144m22p77s1155z9p5s")
    assert routes.chiitoi_shanten(h) == 0 and routes.regular_shanten(h) == 3
    print("向聴数（形ごと）: OK")


def test_chiitoi_ukeire_bruteforce():
    """七対子の受け入れを、引いて切る全通りで数えたものと比べる。"""
    rnd = random.Random(2)
    for _ in range(100):
        kinds = rnd.sample(range(34), 6)
        tiles = []
        for k in kinds[:rnd.randint(2, 5)]:
            tiles += [k, k]
        while len(tiles) < 13:
            t = rnd.randrange(34)
            if tiles.count(t) < 4:
                tiles.append(t)
        h13 = [tiles.count(t) for t in range(34)]
        rem = [4 - h13[t] for t in range(34)]
        base = routes.chiitoi_shanten(h13)
        brute = 0
        for t in range(34):
            if rem[t] <= 0:
                continue
            h14 = list(h13)
            h14[t] += 1
            done = sum(1 for x in h14 if x == 2) == 7          # 和了形（七対子）
            best = min(routes.chiitoi_shanten([h14[i] - (i == d) for i in range(34)]) for d in range(34) if h14[d])
            brute += rem[t] if (done or best < base) else 0
        assert routes.chiitoi_ukeire(list(h13), rem) == brute
    print("七対子の受け入れ: OK")


def test_lean_and_side():
    # 面子2つ（123m・456p）と対子4組（77m・99p・22s・55z）。通常の手は一向聴、七対子は二向聴（計画の D3 の形）。
    # 通常の手の最善は対子の片方を切る打牌、七対子の最善は面子を崩す打牌で、面子を崩す打牌は七対子寄り。
    h = parse_hand("12377m45699p22s55z")
    assert sum(h) == 14
    c = routes.classify(h)
    assert c["pairs"] == 4 and c["cmp"] == ">" and c["reg_sh14"] == 1 and c["chi_sh14"] == 2
    assert set(c["reg_best"]) == {6, 17, 19, 31}
    assert set(c["side"]) == set(c["lean"]) == {0, 1, 2, 12, 13, 14}
    # 対子5組で七対子の向聴数が通常の手より小さい手
    h2 = parse_hand("1144m2299p77s13z59s")
    c2 = routes.classify(h2)
    assert sum(h2) == 14 and c2["pairs"] == 5 and c2["cmp"] == "<"
    assert set(c2["lean"]) <= set(c2["chi_best"]) | {r["tile"] for r in routes.route_table(h2)}
    print("七対子側・七対子寄り: OK")


def test_quantities_names():
    q = quantities(parse_hand("1144m22p77s1155z9p5s"))
    assert q["scalar"]["sh14_all"] == 0 and q["scalar"]["sh14_reg"] == 3
    assert reg_version("sh14_all/8") == "sh14_reg/8" and reg_version("n_kinds/34") is None
    assert value_of(q, "sh14_reg/8")[0] == 3 / 8
    assert len(value_of(q, "keep_all")) == 34
    print("入力の量: OK")


def random_game(rnd, n_kyoku=2, pair_bias=0.7):
    """鳴き・立直なしで、全員の手が見える簡単な対局（対子を残しやすい打ち方）を作る。"""
    ev = [{"type": "start_game", "names": ["a", "b", "c", "d"], "game_uuid": f"g{rnd.random():.8f}"}]
    for ky in range(n_kyoku):
        wall = [tile_to_mjai(t // 4) for t in range(136)]
        rnd.shuffle(wall)
        hands = [[wall.pop() for _ in range(13)] for _ in range(4)]
        ev.append({"type": "start_kyoku", "bakaze": "E", "kyoku": ky + 1, "honba": 0, "kyotaku": 0, "oya": ky % 4,
                   "dora_marker": wall.pop(), "scores": [25000] * 4, "tehais": [list(h) for h in hands]})
        seat = ky % 4
        for _ in range(70):
            if not wall:
                break
            p = wall.pop()
            ev.append({"type": "tsumo", "actor": seat, "pai": p})
            hands[seat].append(p)
            singles = [x for x in hands[seat] if hands[seat].count(x) == 1]
            out = rnd.choice(singles) if singles and rnd.random() < pair_bias else rnd.choice(hands[seat])
            hands[seat].remove(out)
            ev.append({"type": "dahai", "actor": seat, "pai": out, "tsumogiri": out == p})
            seat = (seat + 1) % 4
        ev.append({"type": "ryukyoku", "deltas": [0, 0, 0, 0]})
        ev.append({"type": "end_kyoku"})
    ev.append({"type": "end_game"})
    return ev


def test_positions_sample_analyze():
    rnd = random.Random(3)
    recs = []
    for gi in range(30):
        ev = random_game(rnd)
        rs, skipped = positions_in_game(ev, {0, 2}, gid=f"g{gi}", min_pairs=2)
        for r in rs:
            assert r["seat"] in (0, 2) and sum(r["hand"]) == 14 and r["pairs"] >= 2
            assert r["act"] in [row["tile"] for row in r["rows"]]
            r["file"], r["date"] = f"g{gi}.json.gz", "2026-12-22"
        recs += rs
    assert recs, "場面が1つも集まらない"
    chosen = sample.choose(recs, seed=0)
    assert chosen and len({(c["id"], c["set"]) for c in chosen}) == len(chosen)
    # 決まった乱数: 2回選んで同じ
    assert [c["id"] for c in sample.choose(recs, seed=0)] == [c["id"] for c in chosen]
    # 作り物の点数: e8 は手本と同じ牌、it は七対子寄りがあればそれを選ぶ。(b′) は手本と同じ
    scores = []
    for c in chosen:
        lean = c["lean"] or c.get("side") or []
        for model, v, pick in (("e8", "a", c["act"]), ("it", "a", lean[0] if lean else c["act"]),
                               ("e8", "b", c["act"]), ("it", "b", c["act"])):
            if v == "b" and c["set"] != "lean":
                continue
            scores.append({"id": c["id"], "set": c["set"], "sub": c["sub"], "model": model, "variant": v,
                           "changed": True, "argmax": pick, "p": {str(pick): 1.0}})
    with tempfile.TemporaryDirectory() as d:
        sp, scp = Path(d) / "s.jsonl.gz", Path(d) / "sc.jsonl.gz"
        for path, rows in ((sp, chosen), (scp, scores)):
            with gzip.open(path, "wt", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        out = Path(d) / "a.json"
        analyze.REPS = 300
        analyze.main(["--sample", str(sp), "--scores", str(scp), "--imit", "e8", "--selfplay", "it",
                      "--out", str(out)])
        res = json.loads(out.read_text())
    c2 = res["check2_all_reference"]
    assert abs(c2["rates"]["teacher"] - c2["rates"]["e8"]) < 1e-9
    assert abs(res["check2"]["rates"]["teacher"] - res["check2"]["rates"]["e8"]) < 1e-9
    if c2["rates"]["it"] > c2["rates"]["e8"]:
        assert c2["selfplay_minus_imit"]["diff"] > 0
    assert res["sanity"]["unchanged_but_differs"] == 0
    print(f"場面 {len(recs)} 件、選んだ {len(chosen)} 件、集計: OK")


def test_bench_points_and_r2():
    assert bench.ko_value(2) == (1600, (400, 800)) and bench.ko_value(5)[0] == 8000 and bench.ko_value(6)[0] == 12000
    h13 = parse_hand("1144m2299p77s55z3s")
    assert bench.chiitoi_wait(h13) == 20
    # オーラス、自分（席3・子）がラスで3着と 7,000 点差。黙聴は 2翻 1,600（ツモ 3翻 3,200）で届かない。
    # 立直して裏ドラが2翻乗ると 5翻 8,000 で届く → 本問の形。
    scores = [40000, 30000, 18000, 11000]
    same, up, han = bench.r2_check(scores, 3, 0, h13, 20, dora=[], n_red=0, honba=0, kyotaku=0)
    assert han == 2 and same and up
    # 3着との差が 1,000 点なら、黙聴のロンでも上がる → 対の形
    same2, up2, _ = bench.r2_check([40000, 30000, 12000, 11000], 3, 0, h13, 20, [], 0, 0, 0)
    assert not same2 and up2
    print("点数と R2 の判定: OK")


def test_bench_mine_and_sheet():
    rnd = random.Random(7)
    cands = []
    for gi in range(150):
        ev = random_game(rnd, pair_bias=0.85)
        rows = bench.mine_game(ev, f"g{gi}")
        for r in rows:
            r["id"] = f"{r['type']}:g{gi}:{r['ky']}:{r['seat']}:{r['turn']}"
            assert sum(r["hand"]) in (13, 14)
        cands += rows
    kinds = {(c["type"], c["kind"]) for c in cands}
    assert ("D3", "main") in kinds and ("E2", "contrast") in kinds and ("E3", "main") in kinds, kinds
    chosen = bench.select(cands)
    assert all(sum(1 for c in chosen if c["type"] == t and c["kind"] == k) <= n
               for t, (nm, nc) in bench.PLAN.items() for k, n in (("main", nm), ("contrast", nc)))
    tiles = Path("/mnt/project-files/holojan/questionnaire/tiles")
    if tiles.exists():
        with tempfile.TemporaryDirectory() as d:
            cp = Path(d) / "c.jsonl.gz"
            with gzip.open(cp, "wt", encoding="utf-8") as f:
                for c in cands:
                    f.write(json.dumps(c) + "\n")
            bench.main(["sheet", "--candidates", str(cp), "--tiles", str(tiles), "--out", str(Path(d) / "o")])
            assert (Path(d) / "o" / "answers.csv").exists() and (Path(d) / "o" / "SHA256.txt").exists()
    print(f"ベンチマークの候補 {len(cands)} 件、選んだ {len(chosen)} 問: OK")


def test_bench_custom_spec():
    """手で書いた問（R2 の本問と対）を読み、R2 の点差の確かめが合うこと。ラス目でない R2 は止まること。"""
    base = {"type": "R2", "round": "S4", "oya": 0, "seat": 3, "turn": 12, "wall": 22,
            "hand": "1144m2299p77s66z3s", "discarded": "8p", "dora": ["2s"]}
    c = bench.from_spec({**base, "kind": "main", "scores": [40000, 30000, 18000, 11000]})
    assert c["r2_check"] == {"dama_same_place": True, "riichi_can_rise": True, "han_dama": 2} and c["wait"] == 20
    c2 = bench.from_spec({**base, "kind": "contrast", "scores": [40000, 30000, 12500, 11500]})
    assert c2["r2_check"]["dama_same_place"] is False
    try:
        bench.from_spec({**base, "scores": [40000, 30000, 12000, 17000]})
        raise AssertionError("ラス目でない R2 が通った")
    except ValueError:
        pass
    e3 = bench.from_spec({"type": "E3", "round": "E2", "oya": 1, "seat": 0, "turn": 4, "wall": 55,
                          "hand": "1199m99p11s2345p3z", "called_tile": "1m", "from": 2})
    assert e3["called_tile"] == 0 and sum(e3["hand"]) == 13
    print("手で作る問の読み込み: OK")


def test_probe_and_delta_rewrite():
    """作り物の入力で、チャンネルの突き合わせ（replace と delta）と (b′) の入れ替えを確かめる。"""
    import numpy as np
    from research.chiitoitsu.inputs import rewrite, value_of
    from research.chiitoitsu.probe_channels import match_channels
    rnd = random.Random(11)
    recs = []
    while len(recs) < 400:
        rs, _ = positions_in_game(random_game(rnd, n_kyoku=1, pair_bias=0.85), {0, 1, 2, 3}, min_pairs=3)
        recs += rs
    recs = recs[:400]
    qs = [quantities(r["hand"], r["visible"]) for r in recs]
    differ = np.array([q["scalar"]["sh14_all"] != q["scalar"]["sh14_reg"] for q in qs])
    X = np.zeros((len(qs), 5, 34), dtype=np.float32)
    for i, q in enumerate(qs):
        X[i, 0] = value_of(q, "sh14_all/8")
        uk = np.array(value_of(q, "uk_best_all_vis/80"))
        same = value_of(q, "uk_best_all_vis/80") == value_of(q, "uk_best_reg_vis/80")
        X[i, 1] = uk + (0.5 / 80 if same and i % 3 == 0 else 0.0)     # 形に関係しない場面だけ、式がずれる
        X[i, 2] = 0.25
        X[i, 3] = value_of(q, "n_kinds/34")
        X[i, 4] = value_of(q, "sh14_reg/8")
    ok, channels, near = match_channels(X, qs, differ)
    got = {r["ch"]: (r["quantity"], r["mode"]) for r in ok}
    assert got.get(0) == ("sh14_all/8", "replace") or got.get(0, ("",))[0].endswith("_all/8"), got
    assert got.get(1) == ("uk_best_all_vis/80", "delta"), got
    assert 2 not in got and 3 not in got and 4 not in got, got
    cmap = {"channels": ok}
    for i in range(0, 400, 37):
        y = rewrite(X[i], recs[i]["hand"], cmap, recs[i]["visible"])
        q = qs[i]
        assert np.allclose(y[0], value_of(q, got[0][0].replace("_all", "_reg")))
        if value_of(q, "uk_best_all_vis/80") == value_of(q, "uk_best_reg_vis/80"):
            assert np.allclose(y[1], X[i, 1])                       # 形で変わらない場面は触らない
        else:
            assert np.allclose(y[1], value_of(q, "uk_best_reg_vis/80"))
        assert np.allclose(y[2:], X[i, 2:])
    print("チャンネルの突き合わせと (b′) の入れ替え: OK", {k: v for k, v in got.items()})


def _brute_regular(counts):
    """通常の手の向聴数の総当たり（面子・搭子・雀頭の取り方を全部試す）。8 − 2×面子 − 搭子 − 雀頭 の最小。"""
    c = list(counts)
    best = [8]

    def rec(i, m, t, head):
        while i < 34 and c[i] == 0:
            i += 1
        if i >= 34:
            best[0] = min(best[0], 2 * (4 - m) - min(t, 4 - m) - head)
            return
        if c[i] >= 3:
            c[i] -= 3; rec(i, m + 1, t, head); c[i] += 3              # noqa: E702
        if i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
            for d in (0, 1, 2): c[i + d] -= 1                          # noqa: E701
            rec(i, m + 1, t, head)
            for d in (0, 1, 2): c[i + d] += 1                          # noqa: E701
        if c[i] >= 2:
            c[i] -= 2
            if not head:
                rec(i, m, t, 1)
            rec(i, m, t + 1, head)
            c[i] += 2
        for d in (1, 2):
            if i < 27 and i % 9 <= 8 - d and c[i + d]:
                c[i] -= 1; c[i + d] -= 1; rec(i, m, t + 1, head); c[i] += 1; c[i + d] += 1   # noqa: E702
        c[i] -= 1; rec(i, m, t, head); c[i] += 1                        # noqa: E702
    rec(0, 0, 0, 0)
    return best[0]


def test_regular_shanten_bruteforce():
    """通常の手だけの向聴数を総当たりと比べる（calculate_shanten との突き合わせは3つの形の最小しか確かめないため）。"""
    rnd = random.Random(5)
    for k in range(600):
        size = 14 if k % 2 == 0 else 13
        if k % 4 < 2:
            tiles = rnd.sample(range(136), size)
        else:
            tiles = []
            for kk in rnd.sample(range(34), 6)[:rnd.randint(3, 6)]:
                tiles += [kk * 4, kk * 4 + 1]
            tiles += rnd.sample([t for t in range(136) if t not in tiles], size - len(tiles))
        cnt = [0] * 34
        for t in tiles:
            cnt[t // 4] += 1
        assert _brute_regular(cnt) == routes.regular_shanten(cnt), cnt
    print("通常の手の向聴数（総当たりと比べて）: OK")


def test_bot_lean():
    """七対子寄りの多い打ち手だけが外れ、外したあとの割合が下がること。"""
    from research.chiitoitsu.bot_lean import decide
    rnd = random.Random(0)
    recs = []
    for g in range(300):
        for seat in range(4):
            for _ in range(5):
                p = 0.4 if seat == 0 else 0.1
                recs.append({"g": f"g{g}", "file": f"f{g}", "seat": seat, "pairs": 4, "cmp": "<", "lean": [1],
                             "lean_kind": "plain", "act": 1 if rnd.random() < p else 2})
    res = decide(recs, lambda f, s: s, {0: 100, 1: 100, 2: 100, 3: 100})
    assert res["excluded"] == [0] and res["rate_after"] < res["overall_rate"] and res["seats_kept_share"] == 0.75
    print("打ち手ごとの七対子寄り: OK")


def test_autobench():
    """自動の問: D3 の条件、役満の見分け、R2 の半荘が終わるかの確かめ、牌譜からの拾い出し。"""
    from research.chiitoitsu import autobench
    from research.chiitoitsu.replay import walk

    class K:
        pass
    k = K()
    k.melds, k.open_melds, k.riichi, k.declaring = [0] * 4, [False] * 4, [False] * 4, [False] * 4
    k.dora, k.bakaze, k.jikaze, k.reds = [], 27, [27, 28, 29, 30], [[0] * 34 for _ in range(4)]
    k.meld_tiles = [[] for _ in range(4)]
    h = parse_hand("12377m45699p22s88s")          # 面子2つ＋対子4組（ドラ・役牌の対子なし）
    q = autobench.d3_question(k, 0, h, 0, [0] * 34)
    assert q and q[0] == "D3" and set(q[1]) == {0, 1, 2, 12, 13, 14}, q
    h_yak = parse_hand("12377m45699p22s55z")      # 白の対子 → 打点の理由があるので D3 にしない
    assert autobench.d3_question(k, 0, h_yak, 0, [0] * 34) is None
    dead = [0] * 34
    dead[6] = 2                                   # 7m が場に2枚 → 死に対子
    assert autobench.d3_question(k, 0, h, 0, dead) is None
    h5 = parse_hand("1144m2299p77s1z3s5s9s")      # 対子5組、通常の手は遠い
    q5 = autobench.d3_question(k, 0, h5, 0, [0] * 34)
    assert q5 and q5[0] == "D3c" and set(q5[1]) <= {0, 3, 10, 17, 24}, q5
    assert autobench.yakuman_tsumo(k, 0, parse_hand("19m19p19s12345677z")) == "kokushi"
    assert autobench.yakuman_tsumo(k, 0, parse_hand("555666777z123m11p")) == "daisangen"
    assert autobench.yakuman_tsumo(k, 0, parse_hand("111333m555p777s99s")) == "suuankou"
    same, up, han, ends = autobench.r2_check_tops([40000, 30000, 18000, 11000], 3, 0,
                                                  parse_hand("1144m2299p77s66z3s"), 20, [], 0, 0, 0)
    assert same and up and ends
    *_, ends2 = autobench.r2_check_tops([26000, 25000, 25000, 24000], 3, 0,
                                        parse_hand("1144m2299p77s66z3s"), 20, [], 0, 0, 0)
    assert not ends2                              # 誰も 30000 に届かない → 西入があるので問にしない
    rnd = random.Random(21)
    rows = []
    for gi in range(120):
        rows += autobench.mine_game(random_game(rnd, pair_bias=0.85), f"g{gi}", "x")
    types = {r["type"] for r in rows}
    assert "D3c" in types or "D3" in types, types
    for r in rows:
        r["id"] = f"{r['type']}:{r['g']}:{r['ky']}:{r['seat']}:{r['turn']}"
        if r["type"] in ("D3", "D3c"):
            assert r["must_not"] and r["act"] in range(34)
    chosen = autobench.select(rows, per_type=5)
    assert all(sum(1 for c in chosen if c["type"] == t) <= 5 for t in types)
    print("自動の問:", {t: sum(1 for r in rows if r["type"] == t) for t in sorted(types)}, "OK")



def _h(*kinds):
    h = [0] * 34
    for t in kinds:
        h[t] += 1
    return h


def test_guard_r2_candidates():
    """R2 の決まりの層の判定（手で計算した値と比べる）。"""
    from research.chiitoitsu import guard as g
    vis = [0] * 34
    # 1m1m 3m3m 5p5p 7p7p 2s2s 9s9s + 4m + 東。七対子2翻: ロン1600、ツモ 800/1600。立直のロン3翻は3200
    hand = _h(0, 0, 2, 2, 13, 13, 15, 15, 19, 19, 26, 26, 3, 27)
    sc = [40000, 30000, 17000, 13000]
    base = dict(seat=3, oya=0, round_="S4", honba=0, kyotaku=0, dora=[32], visible=vis, wall=30)
    c = g.r2_candidates(hand, [], sc, **base)
    assert [x["discard"] for x in c] == [3, 27] and c[0]["wait"] == 27 and c[0]["han_dama"] == 2
    assert all(x["up_without_ura"] for x in c) and c[0]["wait_left"] == 3
    # 動かない: 親、ラスでない、東4局、黙聴でも上がる点差、黙聴の和了でも半荘が終わらない、もう和了形
    assert g.r2_candidates(hand, [], sc, **{**base, "oya": 3}) == []
    assert g.r2_candidates(hand, [], [40000, 30000, 12000, 18000], **base) == []
    assert g.r2_candidates(hand, [], sc, **{**base, "round_": "E4"}) == []
    assert g.r2_candidates(hand, [], [40000, 30000, 14000, 13000], **base) == []
    assert g.r2_candidates(hand, [], [29000, 28000, 27000, 16000], **base) == []
    assert g.r2_candidates(_h(0, 0, 2, 2, 13, 13, 15, 15, 19, 19, 26, 26, 27, 27), [], sc, **base) == []
    # 通常の手の聴牌が取れる14枚では動かない（123m 456p 789s 東東 + 1s1s2s + 9m: 9m を切ると通常の聴牌）
    reg = _h(0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 18, 18, 8)
    assert g.r2_candidates(reg, [], sc, **base) == []
    # 赤5: 5p の対子の片方が赤なら3翻になり、黙聴のロンで上がるので動かない
    assert g.r2_candidates(hand, [13], sc, **base) == []
    # 赤5を切るときは数えない: 浮き牌が赤5p と東。赤を切ると2翻で動く、東を切ると赤が残り3翻で動かない
    hand2 = _h(0, 0, 2, 2, 11, 11, 15, 15, 19, 19, 26, 26, 13, 27)
    c2 = g.r2_candidates(hand2, [13], sc, **base)
    assert [x["discard"] for x in c2] == [13] and not c2[0]["keep_red"]
    # 混老頭（2翻）: 1m9m1p9p1s9s の対子 + 東と白。4翻（ロン6400）になり、黙聴のロンで上がる
    hr = _h(0, 0, 8, 8, 9, 9, 17, 17, 18, 18, 26, 26, 27, 31)
    assert g.chiitoi_han(_h(0, 0, 8, 8, 9, 9, 17, 17, 18, 18, 26, 26, 27, 27), [], 0) == 4
    assert g.r2_candidates(hr, [], sc, **base) == []
    # 字一色は役満
    assert g.chiitoi_han(_h(27, 27, 28, 28, 29, 29, 30, 30, 31, 31, 32, 32, 33, 33), [], 0) == 13
    # 点数（手で計算）: 2翻のロンは1600、ツモは 800/1600
    r = g.win_results(sc, 3, 0, 2, 0, 0, False)
    assert r["ron_from_2"][1] == [40000, 30000, 15400, 14600] and r["tsumo"][1] == [38400, 29200, 16200, 16200]
    assert r["tsumo"][0] == 4                      # 同点は起家に近い席が上
    rr = g.win_results(sc, 3, 0, 3, 1, 1, True)    # 立直・3翻・1本場・供託1本: 3200+300+2000
    assert rr["ron_from_2"][1] == [40000, 30000, 13500, 17500]


class _A:
    def __init__(self, kind, tile=None):
        self.action_type = kind
        self.tile = tile


class _AT:
    DISCARD, RIICHI, PASS, TSUMO = "DISCARD", "RIICHI", "PASS", "TSUMO"


class _Obs:
    def __init__(self, seat, hand, events, legal):
        self.player_id = seat
        self.hand = hand
        self._ev = events
        self._legal = legal

    def new_events(self):
        return self._ev

    def legal_actions(self):
        return self._legal


class _Inner:
    def __init__(self, tile):
        self.tile = tile

    def new_game(self, *a):
        pass

    def act(self, obs):
        for a in obs.legal_actions():
            if a.action_type == "DISCARD" and a.tile == self.tile:
                return a
        return obs.legal_actions()[0]


def test_guard_agent():
    """GuardedAgent: MJAI の記録を積み上げ、R2 の場面だけ立直と打牌を返す。"""
    from research.chiitoitsu import guard as g
    names = ["1m", "1m", "3m", "3m", "5p", "5p", "7p", "7p", "2s", "2s", "9s", "9s", "4m"]
    ids = [0, 1, 8, 9, 53, 54, 60, 61, 76, 77, 104, 105, 12]       # 5p は赤でない（52 が赤）
    start = {"type": "start_kyoku", "bakaze": "S", "kyoku": 4, "honba": 0, "kyotaku": 0, "oya": 0,
             "dora_marker": "P", "scores": [40000, 30000, 17000, 13000],
             "tehais": [["?"] * 13, ["?"] * 13, ["?"] * 13, names]}
    tsumo = {"type": "tsumo", "actor": 3, "pai": "E"}
    hand = ids + [108]
    legal = [_A("DISCARD", t) for t in hand] + [_A("RIICHI")]
    ag = g.GuardedAgent(_Inner(0), action_type=_AT)             # モデルは 1m を切る（R2 の候補ではない）
    ag.new_game()
    a1 = ag.act(_Obs(3, hand, [start, tsumo], legal))
    assert a1.action_type == "RIICHI" and ag.fired == 1
    legal2 = [_A("DISCARD", 12), _A("DISCARD", 108)]
    a2 = ag.act(_Obs(3, hand, [{"type": "reach", "actor": 3}], legal2))
    assert a2.tile == 12 and ag.not_found == 0                 # 4m を切って東の単騎（見えていない枚数が同じなら番号の小さい牌）
    # モデルの打牌が候補なら、それを使う
    ag2 = g.GuardedAgent(_Inner(108), action_type=_AT)
    ag2.new_game()
    assert ag2.act(_Obs(3, hand, [start, tsumo], legal)).action_type == "RIICHI"
    assert ag2.act(_Obs(3, hand, [{"type": "reach", "actor": 3}], legal2)).tile == 108
    # 親なら動かない（モデルの手をそのまま返す）
    ag3 = g.GuardedAgent(_Inner(0), action_type=_AT)
    ag3.new_game()
    a3 = ag3.act(_Obs(3, hand, [{**start, "oya": 3}, tsumo], legal))
    assert a3.action_type == "DISCARD" and a3.tile == 0 and ag3.fired == 0
    # 他家の立直棒（reach_accepted）は点数と供託に入る
    st = g.SeatState()
    st.feed([start, {"type": "tsumo", "actor": 2, "pai": "?"}, {"type": "reach", "actor": 2},
             {"type": "dahai", "actor": 2, "pai": "9p", "tsumogiri": True}, {"type": "reach_accepted", "actor": 2}])
    snap = st.snapshot(3)
    assert snap["scores"] == [40000, 30000, 16000, 13000] and snap["kyotaku"] == 1 and snap["visible"][17] == 1


def test_guard_check():
    """段2 の数え上げ（見えるイベントの側と牌譜の側が一致し、R2 の場面で動く）と、段3 の条件を外した場面。"""
    from research.chiitoitsu import guard_check as gc
    names = ["1m", "1m", "3m", "3m", "5p", "5p", "7p", "7p", "2s", "2s", "9s", "9s", "4m"]
    other = [["1p", "2p", "3p", "4p", "6p", "8p", "9p", "1s", "3s", "4s", "5s", "6s", "7s"]] * 3
    start = {"type": "start_kyoku", "bakaze": "S", "kyoku": 4, "honba": 0, "kyotaku": 0, "oya": 0,
             "dora_marker": "P", "scores": [40000, 30000, 17000, 13000], "tehais": other + [names]}
    ev = [{"type": "start_game"}, start, {"type": "tsumo", "actor": 3, "pai": "E"},
          {"type": "reach", "actor": 3}, {"type": "dahai", "actor": 3, "pai": "4m", "tsumogiri": False},
          {"type": "reach_accepted", "actor": 3}, {"type": "ryukyoku"}, {"type": "end_kyoku"}, {"type": "end_game"}]
    out, fired = gc.check_game(ev, "g")
    assert out["r2_all"] == 1 and out["fired"] == 1 and out["r2_missed"] == 0 and out["log_view_mismatch"] == 0
    assert out["extra_other"] == 0 and fired[0]["declared"] and fired[0]["up_without_ura"]
    q = {"type": "R2", "hand": [0] * 34, "seat": 3, "oya": 0, "round": "S4", "scores": [40000, 30000, 17000, 13000]}
    for t in (0, 0, 2, 2, 13, 13, 15, 15, 19, 19, 26, 26, 3, 27):
        q["hand"][t] += 1
    assert gc._cands(q)
    vs = {n: gc._cands(q, sc, oya) for n, sc, oya in gc.variants(q)}
    assert set(vs) == {"dealer", "not_last", "top_below_30000"} and not any(vs.values()), vs

if __name__ == "__main__":
    test_shanten_forms()
    test_regular_shanten_bruteforce()
    test_chiitoi_ukeire_bruteforce()
    test_lean_and_side()
    test_quantities_names()
    test_positions_sample_analyze()
    test_bench_points_and_r2()
    test_bench_mine_and_sheet()
    test_bench_custom_spec()
    test_probe_and_delta_rewrite()
    test_bot_lean()
    test_autobench()
    test_guard_r2_candidates()
    print("R2 の決まりの層: OK")
    test_guard_agent()
    print("決まりの層の包み: OK")
    test_guard_check()
    print("決まりの層の数え上げ: OK")
    print("すべて OK")
