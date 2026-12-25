"""research/advice（打牌の相談 v0a）のテスト。riichienv も torch も使いません。

  python tests/test_advice.py
"""

import gzip
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from research.advice import advise  # noqa: E402
from research.advice.confidence import assess, threshold_from  # noqa: E402
from research.advice.explain import DISCLAIMER, RANK_LINE, candidates, check_text, render  # noqa: E402
from research.advice.facts import danger, facts_for, favors, score_situation  # noqa: E402
from research.advice.position import ALWAYS_ASK, REQUIRED, NeedInfo, positions_in_game, validate  # noqa: E402
from test_chiitoitsu import random_game  # noqa: E402
from tileeff.tiles import parse_hand, parse_tiles  # noqa: E402


def base_pos(hand="123456m345p678s11z", **kw):
    """東1局、自分は席0で親、立直なし。"""
    h = parse_hand(hand)
    pos = {"hand": h, "reds": [], "melds": 0, "meld_tiles": [], "open_melds": False, "dora": [],
           "bakaze": 27, "seat": 0, "oya": 0, "round": "E1", "scores": [25000] * 4, "honba": 0, "kyotaku": 0,
           "riichi": [False] * 4, "genbutsu": [[]] * 4, "rivers": [[], [], [], []], "visible": [0] * 34,
           "turn": 5, "wall": 50, "rule": "tenhou-4p", "assumed_fields": [], "user_candidates": []}
    pos.update(kw)
    return pos


def riichi_pos(river2, genbutsu2, visible=None, hand="123456m345p678s1z5z"):
    """対面（席2）が立直。river2・genbutsu2 は "1m9p" のような書き方。"""
    riv = [[t, False] for t in parse_tiles(river2)]
    vis = visible or [0] * 34
    return base_pos(hand, riichi=[False, False, True, False],
                    genbutsu=[[], [], sorted(set(parse_tiles(genbutsu2))), []],
                    rivers=[[], [], riv, []], visible=vis)


def test_danger_categories():
    """危険度の分類を手で作った10の局面で確かめる（計画 5. の M1）。"""
    t = parse_tiles
    p = riichi_pos("1m4p", "1m4p6s")
    assert danger(p, t("6s")[0]) == {2: "現物"}          # 他家が立直のあとに切った牌も現物
    assert danger(p, t("1m")[0]) == {2: "現物"}
    p = riichi_pos("1m7m", "1m7m")
    assert danger(p, t("4m")[0]) == {2: "筋"}            # 1・7 の両方 → 中筋
    p = riichi_pos("1m", "1m")
    assert danger(p, t("4m")[0]) == {2: "片筋"}
    p = riichi_pos("6m", "6m")
    assert danger(p, t("3m")[0]) == {2: "筋"}            # 3 は 6 だけで筋
    assert danger(p, t("9m")[0]) == {2: "筋"}            # 9 は 6 で筋
    p = riichi_pos("6m", "6m3p")                         # 3p は他家が通しただけ → 現物だが、筋の根拠にはしない
    assert danger(p, t("6p")[0]) == {2: "無筋"}
    assert danger(p, t("3p")[0]) == {2: "現物"}
    vis = [0] * 34
    vis[27] = 2
    p = riichi_pos("1m", "1m", visible=vis)
    assert danger(p, 27) == {2: "字牌2枚以上見え"}       # 河に2枚見えている東
    p = riichi_pos("1m", "1m")
    assert danger(p, 31) == {2: "字牌1枚以下見え"}       # 白が自分の手の1枚だけ（切る牌そのものは数えない）
    assert danger(base_pos(), 0) == {}                   # 立直が無ければ分類しない
    print("危険度の分類（10の局面）: OK")


def test_validate_missing_fields():
    """要る欄を1つずつ抜いたら聞き返すか止まる（計画 5. の M1b）。"""
    for f in REQUIRED:
        p = base_pos()
        p[f] = None
        try:
            validate(p)
            raise AssertionError(f"{f} が無いのに通った")
        except NeedInfo as e:
            assert f in e.missing and e.questions[-1] == ALWAYS_ASK and not e.stop, f
    # 立直があるのに河・現物が無い
    p = riichi_pos("1m", "1m")
    p["genbutsu"] = None
    p["rivers"] = None
    try:
        validate(p)
        raise AssertionError("立直者の河が無いのに通った")
    except NeedInfo as e:
        assert set(e.missing) == {"genbutsu", "rivers"} and len(e.questions) == 2
    # 東場の点数は「分からない」なら仮定して進め、assumed_fields に載せる
    p = base_pos(scores=None)
    q = validate(p, unknown={"scores"})
    assert q["scores"] == [25000] * 4 and "scores" in q["assumed_fields"]
    # 南場は止める
    try:
        validate(base_pos(scores=None, round="S2"), unknown={"scores"})
        raise AssertionError("南場で点数を仮定した")
    except NeedInfo as e:
        assert e.stop
    # 3人打ちは断る
    try:
        validate(base_pos(rule="mahjongsoul-3p"))
        raise AssertionError("3人打ちが通った")
    except NeedInfo as e:
        assert e.stop
    # 本場・供託が無ければ 0 と仮定して載せる
    p = base_pos()
    del p["honba"]
    assert "honba" in validate(p)["assumed_fields"]
    # 枚数が合わない
    try:
        validate(base_pos(hand="123456m345p678s1z"))
        raise AssertionError("13枚で通った")
    except NeedInfo as e:
        assert e.missing == ["hand"]
    print("要る欄と聞き返し: OK")


def test_facts_values():
    p = base_pos("123456m345p678s1z5z")     # 東と白の単騎の形（一向聴ではなく、2枚どちらか切れば聴牌）
    f = facts_for(validate(p))
    assert f[27]["shanten"] == 0 and f[31]["shanten"] == 0
    assert f[27]["uk_kinds"] == 1 and f[27]["uk_total"] == 3      # 白の残り3枚
    assert "立直できる" in f[27]["yaku"]
    p = base_pos("2345678m345p6789s", dora=[parse_tiles("5m")[0]])
    f = facts_for(validate(p))
    m5 = parse_tiles("5m")[0]
    assert f[m5]["dora_kept"] == 0 and f[parse_tiles("9s")[0]]["dora_kept"] == 1
    assert "断么九の形" in f[parse_tiles("9s")[0]]["yaku"]
    s = score_situation(base_pos(scores=[30000, 20000, 25000, 25000], round="S4", seat=2, oya=0))
    assert s["place"] == 2 and s["gap_above"] == 5000 and s["gap_below"] == 0 and s["orasu"]
    print("事実の表: OK")


def test_favors_and_unexplained():
    a = {"shanten": 1, "uk_total": 10, "dora_kept": 0, "yaku": [], "danger": {2: "無筋"}}
    b = {"shanten": 1, "uk_total": 12, "dora_kept": 0, "yaku": [], "danger": {2: "現物"}}
    fav = favors(a, b)
    assert fav == {"速さ": "b", "安全": "b", "打点": None}
    p = base_pos("123456m345p678s1z5z")
    p = validate(p)
    facts = facts_for(p)
    conf = assess(p, facts, [(27, 2.0), (31, 1.9)], [(31, 3.0), (27, 1.0)], threshold=0.5)
    assert conf["hesitate"] and conf["split"] and conf["unexplained"]   # 東と白で事実の違いが無い → 説明できない
    assert threshold_from([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) == 0.4
    print("有利な事実と c4: OK")


def fake_ranked(facts, rnd):
    vals = sorted(((t, rnd.gauss(0, 2)) for t in facts), key=lambda kv: -kv[1])
    return vals


def test_render_and_check_on_games():
    """作り物の対局の全局面で、文の数字・牌が事実の表と合い（M1）、断り書きが毎回ある。"""
    rnd = random.Random(5)
    n = bad = 0
    for _ in range(3):
        ev = random_game(rnd, n_kyoku=2)
        for r in positions_in_game(ev, "x", "g")[::7]:
            pos = validate(r["position"])
            facts = facts_for(pos)
            main = fake_ranked(facts, rnd)
            sub = fake_ranked(facts, rnd)
            probs = advise.softmax_of(main)
            conf = assess(pos, facts, main, sub, threshold=0.5)
            text, meta = render(pos, facts, main, probs, conf, "it_01000", None)
            errs = check_text(text, pos, facts, meta["candidates"])
            bad += bool(errs)
            assert all(d in text for d in DISCLAIMER) and RANK_LINE in text
            assert "AI は" in text and "考え" not in text            # 「AI はこう考えた」と書かない
            n += 1
    assert n > 20 and bad == 0, (n, bad)
    # e8-imit を主にしたときは「平均の順位」の文を出さない
    text, _ = render(pos, facts, main, probs, conf, "e8-imit", None)
    assert RANK_LINE not in text
    # わざと数字を変えると見つかる
    wrong = text.replace("受け入れ ", "受け入れ 9", 1) if "受け入れ " in text else text + "受け入れ 97枚"
    assert check_text(wrong, pos, facts, meta["candidates"])
    print(f"文と事実の突き合わせ（{n} 局面）: OK")


def test_render_under_riichi():
    """立直がかかっている局面で、危険度の文が出て、数字と牌が事実の表と合う。"""
    p = validate(riichi_pos("1m7m", "1m7m3p", hand="123456m345p678s3p5z"))
    facts = facts_for(p)
    main = [(31, 3.0), (parse_tiles("3p")[0], 2.9)] + [(t, 0.0) for t in facts if t not in (31, parse_tiles("3p")[0])]
    conf = assess(p, facts, main, main, threshold=0.5)
    text, meta = render(p, facts, main, advise.softmax_of(main), conf, "it_01000", "立直")
    assert "対面の立直に現物" in text and "対面の立直に字牌（ほかに0枚見え）" in text
    assert "3筒 は対面の立直に現物" in text                       # 2位に有利な安全の事実も書く
    assert "AI も迷う局面です" in text and "立直を選びます" in text
    assert check_text(text, p, facts, meta["candidates"]) == []
    print("立直がかかった局面の文: OK")


def riichi_game(rnd, south=False):
    """作り物の対局に、席2の立直（6回目の打牌で宣言）を差し込む。south なら南4局で点数をばらす。"""
    ev = random_game(rnd, n_kyoku=1)
    out, n = [], 0
    for e in ev:
        if e.get("type") == "start_kyoku" and south:
            e = {**e, "bakaze": "S", "kyoku": 4, "scores": [31000, 22300, 25000, 21700], "honba": 1, "kyotaku": 1}
        if e.get("type") == "dahai" and e["actor"] == 2:
            n += 1
            if n == 6:
                out += [{"type": "reach", "actor": 2}, e, {"type": "reach_accepted", "actor": 2}]
                continue
        out.append(e)
    return out


def test_dry_run_like_pc():
    """PC の run と同じ形の局面（立直がかかる・字牌を切る・南4局の点数）の全部で M1 が0件（12/25 の外れの再発を防ぐ）。

    12/25 の直しの組で、字牌の分類名「字牌1枚以下見え」の数字が事実の表に無く、M1 を7件外れた。
    手で作った1局面のテストは、たまたま同じ数字が受け入れの種類にあって通っていた。
    """
    rnd = random.Random(11)
    n = honors = south = 0
    for i in range(16):
        for r in positions_in_game(riichi_game(rnd, south=i % 2 == 1), "x", "g"):
            pos = validate(r["position"])
            facts = facts_for(pos)
            main, sub = fake_ranked(facts, rnd), fake_ranked(facts, rnd)
            conf = assess(pos, facts, main, sub, 0.5)
            text, meta = render(pos, facts, main, advise.softmax_of(main), conf, "it_01000", None)
            errs = check_text(text, pos, facts, meta["candidates"])
            assert not errs, (errs, text)
            n += 1
            honors += "字牌（ほかに" in text
            south += "点数:" in text
    assert n > 500 and honors > 30 and south > 100, (n, honors, south)
    print(f"PC と同じ形の乾いた走り（{n} 局面、字牌の危険度の文 {honors}、点数の行 {south}）: M1 0件 OK")


def test_m4_sheet():
    """run の出力と同じ形の作り物から、M4 の用紙ができる（迷う印の有る無し5局面ずつ。loops.md の決まり4）。"""
    rnd = random.Random(21)
    rows, outs = [], []
    for i in range(12):
        for r in positions_in_game(riichi_game(rnd, south=i % 2 == 1), "x", f"g{i}")[::9]:
            pos = validate(r["position"])
            facts = facts_for(pos)
            main, sub = fake_ranked(facts, rnd), fake_ranked(facts, rnd)
            conf = assess(pos, facts, main, sub, 0.5)
            text, meta = render(pos, facts, main, advise.softmax_of(main), conf, "it_01000", None)
            rows.append(r)
            outs.append({"id": f"{r['g']}:{r['ky']}:{r['seat']}:{r['dahai_n']}", "conf": conf, "text": text})
    assert sum(o["conf"]["hesitate"] for o in outs) >= 5 and sum(not o["conf"]["hesitate"] for o in outs) >= 5
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        advise._write_jsonl(d / "test.jsonl.gz", rows)
        advise._write_jsonl(d / "test-out.jsonl.gz", outs)
        advise.main(["m4", "--outputs", str(d / "test-out.jsonl.gz"), "--positions", str(d / "test.jsonl.gz"),
                     "--out", str(d / "m4-sheet.md")])
        md = (d / "m4-sheet.md").read_text(encoding="utf-8")
        key = json.loads((d / "m4-sheet-key.json").read_text(encoding="utf-8"))
        assert md.count("\n## ") == 10 and md.count("- 問1: A / B / C") == 10 and "- 手牌: " in md
        assert sum(k["hesitate"] for k in key) == 5 and len(key) == 10
    print("M4 の用紙: OK")


def test_candidates_keep_user():
    ranked = [(i, 10 - i) for i in range(8)]
    probs = {i: 0.01 for i in range(8)}
    probs[3] = 0.2
    assert candidates(ranked, probs) == [0, 1, 2, 3]
    assert candidates(ranked, probs, user=[7]) == [0, 1, 2, 3, 7]
    probs.update({4: 0.1, 5: 0.1})
    assert candidates(ranked, probs, user=[7]) == [0, 1, 2, 3, 7]      # 5つまで。利用者の手は必ず残す
    print("候補の選び方: OK")


def test_pick_splits_by_game():
    rnd = random.Random(9)
    with tempfile.TemporaryDirectory() as d:
        gd = Path(d) / "games" / "2026-12-22"
        gd.mkdir(parents=True)
        for i in range(24):
            ev = random_game(rnd, n_kyoku=1)
            with gzip.open(gd / f"g{i}.json.gz", "wt", encoding="utf-8") as f:
                f.write("\n".join(json.dumps(e) for e in ev))
        old = advise.N_TUNE, advise.N_TEST
        advise.N_TUNE, advise.N_TEST = 4, 12
        try:
            advise.main(["pick", "--games-dir", str(Path(d) / "games"), "--out-dir", str(Path(d) / "out")])
        finally:
            advise.N_TUNE, advise.N_TEST = old
        tune = advise._read_jsonl(Path(d) / "out" / "tune.jsonl.gz")
        test = advise._read_jsonl(Path(d) / "out" / "test.jsonl.gz")
        assert len(tune) == 4 and len(test) == 12
        assert not ({r["g"] for r in tune} & {r["g"] for r in test})
        assert len({r["g"] for r in test}) == 12                   # 1半荘から1局面まで
    print("局面の選び方（半荘ごとに分ける）: OK")


if __name__ == "__main__":
    test_danger_categories()
    test_validate_missing_fields()
    test_facts_values()
    test_favors_and_unexplained()
    test_render_and_check_on_games()
    test_render_under_riichi()
    test_dry_run_like_pc()
    test_m4_sheet()
    test_candidates_keep_user()
    test_pick_splits_by_game()
    print("すべて OK")
