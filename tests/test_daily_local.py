"""tools/daily_local.py（PC で毎日行う作業）のテスト。ネットには接続しません。

  python tests/test_daily_local.py
"""

import gzip
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import bot_history  # noqa: E402
import daily_local  # noqa: E402
import download_archives  # noqa: E402


def make_zip(path, n_games=2):
    from test_tools import random_game_events
    with zipfile.ZipFile(path, "w") as z:
        for i in range(n_games):
            body = "".join(json.dumps(e) + "\n" for e in random_game_events(i))
            z.writestr(f"logs/g{i}.jsonl.gz", gzip.compress(body.encode()))


def test_daily():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src = d / "src"
        src.mkdir()
        for day in ("2026-12-19", "2026-12-20"):
            make_zip(src / f"{day}.zip")
        index = [{"date": "2026-12-20"}, {"date": "2026-12-19"}, {"date": "2026-12-12"}]
        calls = []

        def fake_download(entry, out):
            target = out / f"{entry['date']}.zip"
            fresh = not target.exists()
            if fresh:
                target.write_bytes((src / f"{entry['date']}.zip").read_bytes())
            calls.append(entry["date"])
            return target, fresh

        stats_args = []
        saved = (download_archives.load_index, download_archives.download, bot_history.main)
        download_archives.load_index = lambda: index
        download_archives.download = fake_download
        bot_history.main = lambda argv: stats_args.append(argv)
        try:
            archives, games = d / "logs", d / "games4p"
            daily_local.main(["--days", "3", "--archives", str(archives), "--games-out", str(games)])
            # 12/12 は CC BY 4.0 の対象外なので取らない。2日とも取り、変換する
            assert calls == ["2026-12-20", "2026-12-19"], calls
            assert len(list(games.glob("2026-12-*/*.json.gz"))) == 4
            manifest = json.loads((games / "manifest.json").read_text())
            assert set(manifest) == {"2026-12-19", "2026-12-20"}, manifest
            assert stats_args and stats_args[0][:2] == ["--bot-id", "918"], stats_args
            # 2回目は取ってあるので、変換もしない
            (games / "manifest.json").unlink()
            daily_local.main(["--days", "2", "--archives", str(archives), "--games-out", str(games), "--no-stats"])
            assert not (games / "manifest.json").exists()
            # 失敗があれば 1 で終わる（成績の集計を失敗させる）
            def boom(argv):
                raise RuntimeError("テスト用の失敗")
            bot_history.main = boom
            try:
                daily_local.main(["--days", "1", "--archives", str(archives), "--games-out", str(games)])
            except SystemExit as e:
                assert e.code == 1
            else:
                raise AssertionError("失敗したのに 1 で終わらなかった")
        finally:
            download_archives.load_index, download_archives.download, bot_history.main = saved
    print("PC で毎日行う作業: OK")


if __name__ == "__main__":
    test_daily()
    print("すべて OK")
