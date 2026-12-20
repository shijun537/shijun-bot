"""tools/ の成績集計・牌譜の取得・学習データ作りを、ネットにつながずに確かめる。

  python tests/test_tools.py

RiichiLab には接続しません。API の応答と ZIP は、ここで作った偽物を使います。
牌譜は RiichiEnv でランダムに打たせた対局から作ります（riichienv が入っていれば動きます）。
"""
import gzip
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bot_history  # noqa: E402
import build_dataset  # noqa: E402
import download_archives  # noqa: E402
from riichilab_data import add_play_stats, default_archives_dir, game_log_url, new_stats, read_events  # noqa: E402


def fake_api(total, page_size=20):
    games = [{"game_id": f"00000000-0000-0000-0000-{i:012d}", "game_type": "ranked", "player_count": 4,
              "played_at": f"2026-12-{20 - i // 10:02d} 12:00:00", "seat": i % 4, "rank": i % 4 + 1,
              "score": 25000 + (2 - i % 4) * 8000, "rating_before": 1500 - i, "rating_delta": 1,
              "mu_before": 10.0, "is_disconnected": i == 3, "is_penalized": False} for i in range(total)]

    def get(url):
        q = dict(p.split("=", 1) for p in url.split("?", 1)[1].split("&"))
        off = int(q["offset"])
        if off and q.get("cursor") != f"c{off}":
            raise AssertionError(f"cursor が渡っていない: {url}")
        page = games[off:off + page_size]
        more = off + page_size < total
        return {"ok": True, "data": {"total": total, "offset": off, "limit": page_size, "games": page,
                                     "has_more": more, "next_cursor": f"c{off + page_size}" if more else None}}
    return get


def test_history():
    rows, total = bot_history.get_history(1, 45, get=fake_api(50))
    assert total == 50 and len(rows) == 45 and len({r["game_id"] for r in rows}) == 45
    lines = bot_history.summary_lines(rows)
    assert "45 試合" in lines[0] and "切断 1 回" in lines[-1], lines
    assert bot_history.to_csv(rows).count("\n") == 46
    vpath = Path(tempfile.mkdtemp()) / "v.csv"
    vpath.write_text("since,label,note\n# comment\n2026-12-19 00:00:00,new,\n2026-12-01 00:00:00,old,\n", encoding="utf-8")
    vs = bot_history.load_versions(vpath)
    assert vs == [("2026-12-01 00:00:00", "old"), ("2026-12-19 00:00:00", "new")], vs
    vl = bot_history.version_lines(rows, vs)
    assert vl[0].startswith("old: 25 試合") and vl[1].startswith("new: 20 試合"), vl
    assert game_log_url("abc", "2026-12-15 14:59:03").endswith("/mjai-logs/2026/12/15/abc.jsonl.gz")
    print("履歴の取得と集計: OK")


def test_play_stats():
    ev = [{"type": "start_game"},
          {"type": "start_kyoku", "tehais": [[]] * 4}, {"type": "pon", "actor": 1}, {"type": "chi", "actor": 1},
          {"type": "hora", "actor": 1, "target": 2, "deltas": [0, 3900, -3900, 0]}, {"type": "end_kyoku"},
          {"type": "start_kyoku", "tehais": [[]] * 4}, {"type": "reach", "actor": 1},
          {"type": "hora", "actor": 3, "target": 1, "deltas": [0, -8000, 0, 8000]}, {"type": "end_kyoku"},
          {"type": "start_kyoku", "tehais": [[]] * 4}, {"type": "ryukyoku"}, {"type": "end_kyoku"},
          {"type": "end_game"}]
    s = add_play_stats(new_stats(), ev, 1)
    assert (s["kyoku"], s["win"], s["deal_in"], s["riichi"], s["call_kyoku"], s["draw"]) == (3, 1, 1, 1, 1, 1), s
    assert s["win_points"] == 3900 and s["deal_in_points"] == 8000
    print("打ち方の集計: OK")


def random_game_events(seed, mode="4p-red-half"):
    from riichienv import GameRule, RiichiEnv
    from riichienv.agents import RandomAgent
    rule = GameRule.default_tenhou()
    env = RiichiEnv(game_mode=mode, rule=rule, seed=seed)
    agent, obs = RandomAgent(), env.reset()
    while not env.done():
        obs = env.step({s: agent.act(o) for s, o in obs.items()})
    return env.mjai_log


def jsonl(events):
    return "".join(json.dumps(e) + "\n" for e in events).encode()


def test_archive_and_dataset():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        g1, g2 = random_game_events(1), random_game_events(2)
        g3 = random_game_events(3, "3p-red-half")
        zpath = d / "2026-12-19.zip"
        with zipfile.ZipFile(zpath, "w") as z:
            z.writestr("2026-12-19/aaaa.jsonl", jsonl(g1))
            z.writestr("2026-12-19/bbbb.jsonl.gz", gzip.compress(jsonl(g2)))
            z.writestr("2026-12-19/cccc.jsonl", jsonl(g3))
            z.writestr("2026-12-19/dddd.jsonl", jsonl(g1[:-5]))  # 途中で切れた牌譜
            z.writestr("2026-12-19/games.json", b'[{"game_id": "aaaa"}]')
        out = d / "games4p"
        date, counts = build_dataset.extract(zpath, out)
        assert date == "2026-12-19" and counts["games_4p"] == 2 and counts["skipped_3p"] == 1, counts
        assert counts["incomplete"] == 1 and (out / date / "games.json").exists(), counts
        files = sorted(out.glob("*/*.json.gz"))
        assert [f.name for f in files] == ["aaaa.json.gz", "bbbb.json.gz"]
        assert read_events(files[0].read_bytes()) == g1
        steps, failed = build_dataset.check_games(files)
        assert not failed and steps > 100, (steps, failed)
        n = build_dataset.export_steps(files, d / "s.jsonl", 50)
        row = json.loads((d / "s.jsonl").read_text().splitlines()[0])
        from riichienv import Observation
        Observation.deserialize_from_base64(row["obs"])
        assert n == 50 and "type" in row["action"]

        old = d / "2026-12-12.zip"
        old.write_bytes(zpath.read_bytes())
        try:
            build_dataset.extract(old, out)
            raise AssertionError("CC BY 4.0 より前の牌譜を取り出してしまった")
        except ValueError:
            pass
    print(f"ZIP からの取り出しと再生（判断の場面 {steps} 件）: OK")


def test_download():
    data = b"zip-bytes"
    sha = hashlib.sha256(data).hexdigest()
    entry = {"date": "2026-12-19", "bytes": len(data), "path": f"archives/mjai/v1/2026-12-19.{sha}.zip"}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        path, fresh = download_archives.download(entry, d, get=lambda url, **k: data)
        assert fresh and path.read_bytes() == data
        _, fresh = download_archives.download(entry, d, get=lambda url, **k: b"never")
        assert not fresh
        bad = dict(entry, date="2026-12-18")
        try:
            download_archives.download(bad, d, get=lambda url, **k: b"zip-bytez")
            raise AssertionError("壊れたファイルを受け入れてしまった")
        except ValueError:
            pass
        try:
            download_archives.download(dict(entry, date="2026-12-12"), d, get=lambda url, **k: data)
            raise AssertionError("CC BY 4.0 より前の日を取ってしまった")
        except ValueError:
            pass
        idx = json.dumps([entry, dict(entry, date="2026-12-13")]).encode()
        assert [e["date"] for e in download_archives.load_index(get=lambda url: idx)] == ["2026-12-19", "2026-12-13"]
        idx2 = json.dumps({"schema_version": 1, "dates": [dict(entry, date="2026-12-13"), entry]}).encode()
        assert [e["date"] for e in download_archives.load_index(get=lambda url: idx2)] == ["2026-12-19", "2026-12-13"]
        try:
            download_archives.load_index(get=lambda url: b'{"schema_version": 1}')
            raise AssertionError("空の一覧を受け入れてしまった")
        except ValueError:
            pass
    print("ZIP のダウンロードと確かめ: OK")


def test_archives_dir():
    """ZIP の置き場所を、環境変数 MAHJONG_LOGS_DIR・--archives・* を含む指定で選べること。"""
    saved = os.environ.pop("MAHJONG_LOGS_DIR", None)
    try:
        assert default_archives_dir() == ROOT / "data" / "riichilab" / "archives"
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d) / "mahjong-logs"
            logs.mkdir()
            with zipfile.ZipFile(logs / "2026-12-19.zip", "w") as z:
                z.writestr("2026-12-19/aaaa.jsonl", jsonl(random_game_events(1)))
            os.environ["MAHJONG_LOGS_DIR"] = str(logs)
            assert default_archives_dir() == logs
            out1 = Path(d) / "from-env"
            build_dataset.main(["--out", str(out1)])
            assert [f.name for f in out1.glob("*/*.json.gz")] == ["aaaa.json.gz"]
            del os.environ["MAHJONG_LOGS_DIR"]
            out2 = Path(d) / "from-option"
            build_dataset.main(["--archives", str(logs), "--out", str(out2)])
            assert [f.name for f in out2.glob("*/*.json.gz")] == ["aaaa.json.gz"]
            out3 = Path(d) / "from-glob"
            build_dataset.main([str(logs / "*.zip"), "--out", str(out3)])
            assert [f.name for f in out3.glob("*/*.json.gz")] == ["aaaa.json.gz"]
    finally:
        os.environ.pop("MAHJONG_LOGS_DIR", None)
        if saved is not None:
            os.environ["MAHJONG_LOGS_DIR"] = saved
    print("牌譜の置き場所の指定（環境変数・--archives・*）: OK")


if __name__ == "__main__":
    test_history()
    test_play_stats()
    test_download()
    test_archive_and_dataset()
    test_archives_dir()
    print("すべて OK")
