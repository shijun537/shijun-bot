"""research/tile_efficiency（牌効率の一致率の調査）のテスト。riichienv で作ったランダムな対局を使います。

  python tests/test_tile_efficiency_study.py
"""

import gzip
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from research.tile_efficiency import analyze, merge_shards, meta, report, rules, win_rules  # noqa: E402
from research.tile_efficiency.replay import decisions, dora_of, final_ranks  # noqa: E402
from tileeff import analyze as tileeff_analyze  # noqa: E402
from tileeff.tiles import parse_tiles  # noqa: E402


def test_dora():
    m = {t: dora_of(t) for t in range(34)}
    assert m[8] == 0 and m[0] == 1 and m[17] == 9 and m[26] == 18
    assert m[30] == 27 and m[27] == 28 and m[33] == 31 and m[31] == 32
    print("ドラ表示牌: OK")


def test_small_game():
    """手で書いた1局。最初の打牌は 9m か 9p が受け入れ最大、1z を切ると向聴数が落ちる。"""
    hand = "239m459p123678s11z"
    tehai = ["2m", "3m", "9m", "4p", "5p", "9p", "1s", "2s", "3s", "6s", "7s", "8s", "E"]
    other = ["?"] * 13
    ev = [{"type": "start_game", "names": ["a", "b", "c", "d"]},
          {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0, "dora_marker": "1s",
           "scores": [25000] * 4, "tehais": [tehai, other, other, other]},
          {"type": "tsumo", "actor": 0, "pai": "E"},
          {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": False},
          {"type": "tsumo", "actor": 1, "pai": "?"},
          {"type": "dahai", "actor": 1, "pai": "1m", "tsumogiri": True},
          {"type": "ryukyoku", "deltas": [3000, -1000, -1000, -1000]},
          {"type": "end_kyoku"}, {"type": "end_game"}]
    recs = list(decisions(ev))
    assert len(recs) == 1, recs  # 手牌の見えない席は数えない
    r = recs[0]
    assert r["is_best"] and r["keeps"] and r["sh_before"] == 1 and r["uk"] == 16 and r["n_best"] == 2, r
    assert r["dora_cut"] is False and r["best_has_dora"] is False
    assert final_ranks(ev) == [1, 2, 3, 4]
    # k枚以内の和了確率（寄り道なし）: 1向聴から2枚で和了する確率。9m と 9p は受け入れも和了確率も同じ形
    rw = list(decisions(ev, win=lambda seat, ky, rec: 0))[0]
    assert rw["wk"] == 2 and rw["is_best_win"] and rw["win_agree"] and 0 < rw["wp"] == rw["wp_best"] < 1, rw
    assert {k: v for k, v in rw.items() if k in r} == r
    # ドラが 9m（表示牌 8m）なら、2m を切る外れは「ドラを残した」にならない（9p を切れば両方できる）
    ev[1]["dora_marker"] = "8m"
    ev[3] = {"type": "dahai", "actor": 0, "pai": "2m", "tsumogiri": False}
    r = list(decisions(ev))[0]
    assert not r["is_best"] and not r["keeps"] and r["keep_value"] is False and r["best_names"] == ["9m", "9p"], r
    ref = tileeff_analyze([parse_tiles(hand).count(t) for t in range(34)])
    assert ref[0].ukeire.total == 16
    # テンパイで、2p 単騎（残り3枚）より北単騎（ドラ表示牌に1枚見えていて残り2枚）を選ぶ → 么九牌の待ち
    t2 = ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "5m", "6m", "7m", "2p"]
    ev2 = [ev[0], dict(ev[1], tehais=[t2, other, other, other], dora_marker="N"),
           {"type": "tsumo", "actor": 0, "pai": "N"}, {"type": "dahai", "actor": 0, "pai": "2p", "tsumogiri": False},
           {"type": "end_kyoku"}, {"type": "end_game"}]
    r = list(decisions(ev2))[0]
    assert (not r["is_best"] and r["keeps"] and r["sh_before"] == 0 and r["yaochu_wait"]
            and (r["uk"], r["uk_best"]) == (2, 3) and r["best_names"] == ["4z"]), r
    # 他家（席1）の立直を受けて、席1の現物（宣言牌の 4p）を切る → 押し引きの記録。ドラは 2s（表示牌 1s）が1枚
    ev3 = [ev[0], dict(ev[1], tehais=[tehai, other, other, other], dora_marker="1s"),
           {"type": "tsumo", "actor": 0, "pai": "E"}, {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": False},
           {"type": "tsumo", "actor": 1, "pai": "?"}, {"type": "reach", "actor": 1},
           {"type": "dahai", "actor": 1, "pai": "4p", "tsumogiri": True}, {"type": "reach_accepted", "actor": 1},
           {"type": "tsumo", "actor": 0, "pai": "4p"}, {"type": "dahai", "actor": 0, "pai": "4p", "tsumogiri": True},
           {"type": "end_kyoku"}, {"type": "end_game"}]
    r = list(decisions(ev3))[1]
    assert r["others_riichi"] == 1 and r["safe"] and r["any_safe"] and r["n_dora"] == 1, r
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "decisions.jsonl.gz"
        with gzip.open(path, "wt") as f:
            f.write(json.dumps(dict(r, name="a", tier="top", rank=1, best_safe=False)) + "\n")
        pf = report.defaultdict(lambda: report.defaultdict(report.Rate))
        report.collect(path, [], pf)
        assert pf[("top", "1", "1枚")]["降り"].result()["p"] == 1.0, dict(pf)
    # 席1が立直せずに 6p・9p 待ちでテンパイ。席0の受け入れ最大は 9m と 9p で、9p は当たり牌
    t1 = ["1m", "2m", "3m", "4m", "5m", "6m", "7s", "8s", "9s", "S", "S", "7p", "8p"]
    ev4 = [ev[0], dict(ev[1], tehais=[tehai, t1, other, other]),
           {"type": "tsumo", "actor": 0, "pai": "E"}, {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": False},
           {"type": "end_kyoku"}, {"type": "end_game"}]
    r = list(decisions(ev4))[0]
    assert (r["dama_tenpai"] == 1 and r["best_any_danger"] and not r["best_danger"] and not r["act_danger"]
            and r["place"] == 1 and r["round"] == "E1"), r
    # 9p が席1の河にあればフリテンなので数えない
    ev5 = [ev[0], dict(ev[1], tehais=[tehai, t1, other, other]),
           {"type": "tsumo", "actor": 1, "pai": "9p"}, {"type": "dahai", "actor": 1, "pai": "9p", "tsumogiri": True},
           {"type": "tsumo", "actor": 0, "pai": "E"}, {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": False},
           {"type": "end_kyoku"}, {"type": "end_game"}]
    r = [x for x in decisions(ev5) if x["seat"] == 0][0]
    assert r["dama_tenpai"] == 0, r
    # 軽い実行: 立直も孤立した字牌もない場面は飛ばし、立直を受けた場面は同じ中身で返す
    assert list(decisions(ev, light=True)) == []
    assert list(decisions(ev3, light=True)) == [x for x in decisions(ev3) if x["others_riichi"]]
    # 東が1枚だけ（孤立した役牌）で、受け入れ最大に入る。東を残して 9m を切る
    t6 = ["2m", "3m", "9m", "4p", "5p", "9p", "1s", "2s", "3s", "6s", "7s", "8s", "E"]
    ev6 = [ev[0], dict(ev[1], tehais=[t6, other, other, other]),
           {"type": "tsumo", "actor": 0, "pai": "5s"}, {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": False},
           {"type": "end_kyoku"}, {"type": "end_game"}]
    r = list(decisions(ev6))[0]
    assert r["iso_yakuhai_best"] and not r["cut_iso_yakuhai"] and r["iso_yakuhai_seen"] == 0, r
    assert list(decisions(ev6, light=True)) == [r]
    print("手で書いた1局: OK")


def test_pushfold_splits():
    """立直者に親がいるか（riichi_dealer）の記録と、rules.py の押し引きの分け直し。"""
    tehai = ["2m", "3m", "9m", "4p", "5p", "9p", "1s", "2s", "3s", "6s", "7s", "8s", "E"]
    other = ["?"] * 13

    def one(oya):
        ev = [{"type": "start_game", "names": ["a", "b", "c", "d"]},
              {"type": "start_kyoku", "bakaze": "E", "kyoku": oya + 1, "honba": 0, "kyotaku": 0, "oya": oya,
               "dora_marker": "1s", "scores": [25000] * 4, "tehais": [tehai, other, other, other]},
              {"type": "tsumo", "actor": 1, "pai": "?"}, {"type": "reach", "actor": 1},
              {"type": "dahai", "actor": 1, "pai": "9m", "tsumogiri": True}, {"type": "reach_accepted", "actor": 1},
              {"type": "tsumo", "actor": 0, "pai": "N"}, {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": False},
              {"type": "end_kyoku"}, {"type": "end_game"}]
        return list(decisions(ev))
    r1, r2 = one(1)[0], one(2)[0]
    assert r1["others_riichi"] == 1 and r1["riichi_dealer"] is True and r2["riichi_dealer"] is False, (r1, r2)
    assert r1["safe"] and r1["is_best"] == r2["is_best"] and r1["sh_before"] == r2["sh_before"], (r1, r2)

    # rules.py: 親の立直では降り、子の立直では押す上位ボットを作り、例外が見つかって採られるか
    def scene(g, dealer, push, turn=8):
        return {"g": g, "tier": "top", "others_riichi": 1, "any_safe": True, "best_safe": False, "n_dora": 0,
                "sh_before": 1, "safe": not push, "is_best": push, "turn": turn, "riichi_dealer": dealer}
    recs = [scene(f"g{i}", d, not d) for i in range(200) for d in (False, False, True)]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        (out / "run.json").write_text(json.dumps({"zips": ["x"], "games_analyzed": 200, "params": {"light": True}}))
        with gzip.open(out / "decisions.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        rules.main(["--out", str(out)])
        res = json.loads((out / "rules.json").read_text())
        sp = res["pushfold_splits"]["立直者に親がいるか"]
        assert res["pushfold_rule"] == ["1向聴は押す"], res["pushfold_rule"]
        assert sp["exceptions"] == ["1向聴・ドラ0枚・親の立直ありは降りる"] and sp["adopt"], sp
        assert sp["with_exceptions"]["p"] == 1.0 and abs(sp["base"]["p"] - 2 / 3) < 1e-9, sp
        assert res["pushfold_splits"]["巡目"]["exceptions"] == [], res["pushfold_splits"]["巡目"]
        # riichi_dealer の無い古い記録なら分け直しは書かない（元の出力のまま）
        with gzip.open(out / "decisions.jsonl.gz", "wt") as f:
            f.writelines(json.dumps({k: v for k, v in r.items() if k != "riichi_dealer"}) + "\n" for r in recs)
        rules.main(["--out", str(out)])
        assert "pushfold_splits" not in json.loads((out / "rules.json").read_text())
        assert "分け直し" not in (out / "rules.md").read_text()
    print("押し引きの分け直し: OK")


def test_random_games_and_pipeline():
    from test_tools import random_game_events
    games = [random_game_events(s) for s in range(4)]
    for i, ev in enumerate(games):
        ev[0]["names"] = [f"bot{(i + s) % 5}" for s in range(4)]
        n_dahai = sum(1 for e in ev if e["type"] == "dahai")
        n_rec = sum(1 for _ in decisions(ev))
        assert 0 < n_rec <= n_dahai, (n_rec, n_dahai)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        z = d / "2026-12-19.zip"
        with zipfile.ZipFile(z, "w") as f:
            for i, ev in enumerate(games):
                body = "".join(json.dumps(e) + "\n" for e in ev).encode()
                f.writestr(f"logs/g{i}.jsonl.gz", gzip.compress(body))
        out = d / "out"
        analyze.main(["--zip", str(z), "--games", "3", "--min-games", "1", "--top", "2", "--workers", "2",
                      "--out", str(out), "--p2", "0.05", "--p3", "0"])
        run = json.loads((out / "run.json").read_text())
        assert run["games_total"] == 4 and run["games_analyzed"] == 3 and run["n_errors"] == 0, run
        recs = [json.loads(x) for x in gzip.open(out / "decisions.jsonl.gz", "rt")]
        assert len(recs) == run["decisions"] > 0
        assert {r["tier"] for r in recs} <= {"top", "other"} and all(r["name"] for r in recs)
        report.main(["--out", str(out)])
        res = json.loads((out / "results.json").read_text())
        allp = res["groups"]["全体|全部"]["is_best"]
        assert allp["n"] == len(recs) and allp["lo"] <= allp["p"] <= allp["hi"]
        old = (out / "results.md").read_text()
        assert "受け入れ最大" in old
        # もう1つの物差し（k枚以内の和了確率）を足しても、今の物差しの記録は1つも変わらない
        outw = d / "outw"
        analyze.main(["--zip", str(z), "--games", "3", "--min-games", "1", "--top", "2", "--workers", "2",
                      "--out", str(outw), "--p2", "0.05", "--p3", "0", "--win-extra", "0"])
        key = lambda r: (r["g"], r["seat"], r["ky"], r["turn"])  # noqa: E731
        new_fields = {"wk", "wp", "wp_best", "is_best_win", "win_agree", "wp_of_ukbest", "wopts", "hand_w"}
        recsw = sorted((json.loads(x) for x in gzip.open(outw / "decisions.jsonl.gz", "rt")), key=key)
        assert [{k: v for k, v in r.items() if k not in new_fields} for r in recsw] == sorted(recs, key=key)
        win = [r for r in recsw if "wp" in r]
        assert win and all(r["sh_before"] <= 1 and 0 <= r["wp"] <= r["wp_best"] <= 1 for r in win)
        assert all(r["is_best_win"] == (r["wp_best"] > 0 and abs(r["wp"] - r["wp_best"]) < 1e-12) for r in win)
        report.main(["--out", str(outw)])
        assert "2つの物差しの比較" in (outw / "results.md").read_text()
        assert "2つの物差しの比較" not in old
        assert all(any(o[0] == r["tile"] for o in r["wopts"]) or not r["keeps"] or r["uk"] < r["uk_best"] - 8
                   for r in win)
        win_rules.main(["--out", str(outw)])
        wr = json.loads((outw / "win_rules.json").read_text())
        assert wr["n_best"] in win_rules.WINDOWS and wr["view1"]
        # 決まり: 受け入れ最大から N 枚以内で良形の受け入れが最大、同点なら受け入れが多いもの
        assert win_rules.rule_choice([[1, 10, 0.1, 2], [2, 8, 0.2, 5], [3, 4, 0.3, 9]], 0) == {1}
        assert win_rules.rule_choice([[1, 10, 0.1, 2], [2, 8, 0.2, 5], [3, 4, 0.3, 9]], 2) == {2}
        assert win_rules.rule_choice([[1, 10, 0.1, 5], [2, 8, 0.2, 5]], 4) == {1}
        # 和了確率最大の牌は、丸めた値どうしで見つかる
        assert win_rules.sets({"wp_best": 0.12345678, "wopts": [[1, 10, 0.123457, 2], [2, 9, 0.1, 5]]}) == ({1}, {1})
        assert all(win_rules.sets(r)[1] for r in win if r["others_riichi"] == 0 and r["wp_best"] > 0
                   and r["is_best_win"] and any(o[0] == r["tile"] for o in r["wopts"]))
        # 分けて調べて（--shard）まとめても、分けずに調べたときと同じ記録・同じ集計になる
        shards = []
        for i in range(2):
            sd = d / f"shard{i}"
            analyze.main(["--zip", str(z), "--games", "3", "--min-games", "1", "--top", "2", "--workers", "2",
                          "--out", str(sd), "--p2", "0.05", "--p3", "0", "--win-extra", "0", "--shard", f"{i}/2"])
            shards.append(sd)
        merged = d / "merged"
        merge_shards.merge(shards, merged)
        recsm = sorted((json.loads(x) for x in gzip.open(merged / "decisions.jsonl.gz", "rt")), key=key)
        assert recsm == recsw, "分けた結果が分けない結果と違う"
        assert json.loads((merged / "bots.json").read_text()) == json.loads((outw / "bots.json").read_text())
        win_rules.main(["--out", str(merged)])
        assert json.loads((merged / "win_rules.json").read_text()) == wr
        out2 = d / "out2"
        analyze.main(["--zip", str(z), "--games", "2", "--min-games", "1", "--top", "2", "--workers", "2",
                      "--out", str(out2), "--reasons"])
        recs2 = [json.loads(x) for x in gzip.open(out2 / "decisions.jsonl.gz", "rt")]
        devs = [r for r in recs2 if not r["is_best"] and r["others_riichi"] == 0 and r["sh_before"] >= 1]
        assert devs and all(r.get("d2") and "tanyao" in r and "hand" in r for r in devs)
        report.main(["--out", str(out2)])
        assert "分類: 打点" in (out2 / "results.md").read_text()
        out3 = d / "out3"
        analyze.main(["--zip", str(z), "--games", "4", "--min-games", "1", "--top", "2", "--workers", "2",
                      "--out", str(out3), "--no-depth2", "--rank-zip", str(z)])
        assert not any(json.loads(x).get("d2") for x in gzip.open(out3 / "decisions.jsonl.gz", "rt"))
        bots = json.loads((out3 / "bots.json").read_text())["bots"]
        assert all(b["other_day_avg_rank"] == b["avg_rank"] for b in bots)  # 同じ ZIP なので同じ
        meta.main(["--out", str(out3), "--min-decisions", "10"])
        m = json.loads((out3 / "meta.json").read_text())
        assert m["view1"]["bots"] == 5 and len(m["view1"]["quintiles"]) == 5, m["view1"]
    print("ランダムな対局で一通り: OK")


if __name__ == "__main__":
    test_dora()
    test_small_game()
    test_pushfold_splits()
    test_random_games_and_pipeline()
    print("すべて OK")
