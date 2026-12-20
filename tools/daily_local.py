"""毎日の作業を手元の PC でまとめて行う（GitHub Actions の data ワークフローの代わり）。

  python tools/daily_local.py               新しい日の牌譜を取り、学習用に変換し、ランク戦のボットの成績を集計する
  python tools/daily_local.py --days 3      新しい順に3日ぶんを確かめる（取ってある日は取り直さない）
  python tools/daily_local.py --no-stats    成績の集計をしない

することは3つです。どれも RiichiLab の公開データだけを読み、トークンは使いません。
1. 牌譜の ZIP を取る（tools/download_archives.py と同じ。保存先は環境変数 MAHJONG_LOGS_DIR、無ければ data/riichilab/archives）
2. その日の ZIP から4人打ちを取り出し、学習用の形にする（tools/build_dataset.py と同じ。保存先は data/riichilab/games4p）
3. ランク戦のボットの成績を集計する（tools/bot_history.py と同じ。保存先は out/history）

やったことは out/daily/daily-<日付>.log にも書きます。どこかで失敗したら、残りもできるだけ行い、最後に 1 で終わります。
Windows のタスク スケジューラで毎朝動かすときは tools/windows/register_daily_task.ps1 を使います。
"""

import argparse
import contextlib
import io
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_dataset  # noqa: E402
import download_archives  # noqa: E402
from riichilab_data import ATTRIBUTION, CC_BY_SINCE, default_archives_dir, write_atomic  # noqa: E402

BOT_ID = 918  # ランク戦のボット（data ワークフローと同じ）


class Tee(io.TextIOBase):
    """画面とログファイルの両方に書く。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)


def fetch(days, out):
    """新しい順に days 日ぶんの ZIP を取り、(日付, パス, 新しく取ったか) を返す。"""
    entries = [e for e in download_archives.load_index() if e["date"] >= CC_BY_SINCE][:days]
    out.mkdir(parents=True, exist_ok=True)
    write_atomic(out / "ATTRIBUTION.md", ATTRIBUTION.format(changes="なし（公開されたままの ZIP）"))
    got = []
    for e in entries:
        path, fresh = download_archives.download(e, out)
        print(f"{e['date']}: {'取りました' if fresh else '取ってあります'} → {path}")
        got.append((e["date"], path, fresh))
    return got


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=2,
                    help="新しい順に何日ぶんを確かめるか（初期値 2。前の日に失敗していても取り戻せるように）")
    ap.add_argument("--archives", type=Path, help="ZIP の置き場所（初期値は環境変数 MAHJONG_LOGS_DIR、無ければ data/riichilab/archives）")
    ap.add_argument("--games-out", type=Path, default=ROOT / "data" / "riichilab" / "games4p", help="学習用の牌譜の保存先")
    ap.add_argument("--bot-id", type=int, default=BOT_ID, help="成績を集計するボットのID")
    ap.add_argument("--no-build", action="store_true", help="学習用への変換をしない")
    ap.add_argument("--no-stats", action="store_true", help="成績の集計をしない")
    ap.add_argument("--rebuild", action="store_true", help="前に取ってあった日も、もう一度学習用に変換する")
    args = ap.parse_args(argv)
    if args.days < 1:
        ap.error("--days は 1 以上にしてください")

    log_dir = ROOT / "out" / "daily"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"daily-{datetime.now():%Y%m%d-%H%M}.log"
    failed = []
    with open(log_path, "w", encoding="utf-8") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        t0 = time.time()
        print(f"開始 {datetime.now():%Y-%m-%d %H:%M}")
        archives = args.archives or default_archives_dir()
        got = []
        try:
            print(f"\n1. 牌譜の ZIP を取る（保存先 {archives}）")
            got = fetch(args.days, archives)
        except Exception:
            failed.append("牌譜の取得")
            traceback.print_exc(file=sys.stdout)

        if not args.no_build:
            todo = [str(p) for _d, p, fresh in got if fresh or args.rebuild]
            print(f"\n2. 学習用に変換する（保存先 {args.games_out}）")
            if not todo:
                print("新しく取った日はありません。")
            else:
                try:
                    build_dataset.main(todo + ["--out", str(args.games_out)])
                except (Exception, SystemExit) as e:
                    if not (isinstance(e, SystemExit) and e.code in (0, None)):
                        failed.append("学習用への変換")
                        traceback.print_exc(file=sys.stdout)

        if not args.no_stats:
            print(f"\n3. ボット {args.bot_id} の成績を集計する（保存先 out/history）")
            try:
                import bot_history
                bot_history.main(["--bot-id", str(args.bot_id), "--logs", "50",
                                  "--versions", str(ROOT / "docs" / "model_versions.csv"),
                                  "--out", str(ROOT / "out" / "history")])
            except (Exception, SystemExit) as e:
                if not (isinstance(e, SystemExit) and e.code in (0, None)):
                    failed.append("成績の集計")
                    traceback.print_exc(file=sys.stdout)

        print(f"\n終わり（{time.time() - t0:.0f}秒）。" + (f"失敗: {'、'.join(failed)}" if failed else "すべて成功。"))
        print(f"ログ: {log_path}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
