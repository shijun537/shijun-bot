"""RiichiLab が日ごとに公開している牌譜のまとめ（ZIP）を取ってくる（トークン不要）。

  python tools/download_archives.py --list            公開されている日と対局数を見る
  python tools/download_archives.py --days 1          いちばん新しい1日ぶんを取る（約90MB）
  python tools/download_archives.py --date 2026-12-15 --date 2026-12-16

保存先は data/riichilab/archives/（Git に入りません）。--out か、環境変数 MAHJONG_LOGS_DIR で別の場所
（たとえば F:\\mahjong-logs）にできます。取ったあと、大きさと SHA-256 を一覧と照らし合わせます。
1日ぶんは 4人打ち約1.3万局・3人打ち約0.9万局、ZIP で約80〜90MB です（2026-12-20 時点の一覧）。
続けて tools/build_dataset.py で4人打ちだけを取り出し、学習に使う形にします。

牌譜は CC BY 4.0（2026-12-13 以降に終わった対局）。出典の書き方は保存先の ATTRIBUTION.md を見てください。
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from riichilab_data import (  # noqa: E402
    ARCHIVE_INDEX, ARCHIVES, ATTRIBUTION, CC_BY_SINCE, default_archives_dir, fetch, write_atomic,
)


def load_index(get=fetch):
    data = json.loads(get(ARCHIVE_INDEX))
    entries = data
    if isinstance(data, dict):  # 今の形は {"schema_version": 1, "dates": [...]}（2026-12-20 確認）
        entries = next((v for k in ("dates", "archives", "entries") if isinstance(v := data.get(k), list)), None)
        if entries is None:     # 知らない形なら、"date" を持つ要素の list を探す
            entries = next((v for v in data.values()
                            if isinstance(v, list) and v and isinstance(v[0], dict) and "date" in v[0]), None)
    if not isinstance(entries, list) or not entries:
        keys = list(data) if isinstance(data, dict) else type(data).__name__
        raise ValueError(f"牌譜の一覧を読めませんでした（形が変わった可能性があります: {keys}）")
    return sorted(entries, key=lambda e: e["date"], reverse=True)


def expected_sha256(entry):
    if entry.get("sha256"):
        return entry["sha256"].lower()
    m = re.search(r"\.([0-9a-f]{64})\.zip$", entry["path"])
    return m.group(1) if m else None


def download(entry, out, get=fetch):
    """1日ぶんを取って確かめる。確かめ済みのファイルがあれば取り直さない。"""
    if entry["date"] < CC_BY_SINCE:
        raise ValueError(f"{entry['date']} は CC BY 4.0 の対象外なので取りません")
    path = out / f"{entry['date']}.zip"
    sha = expected_sha256(entry)
    if path.exists() and check(path, entry, sha):
        return path, False
    data = get(f"{ARCHIVES}/{entry['path'].lstrip('/')}", timeout=600)
    if entry.get("bytes") and len(data) != entry["bytes"]:
        raise ValueError(f"{entry['date']}: 大きさが一覧と違います（{len(data)} / {entry['bytes']} バイト）")
    if sha and hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"{entry['date']}: SHA-256 が一覧と違います。壊れている可能性があります")
    write_atomic(path, data)
    return path, True


def check(path, entry, sha):
    data = path.read_bytes()
    if entry.get("bytes") and len(data) != entry["bytes"]:
        return False
    return not sha or hashlib.sha256(data).hexdigest() == sha


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="一覧を見るだけ")
    ap.add_argument("--days", type=int, default=0, help="新しい順にこの日数ぶんを取る")
    ap.add_argument("--date", action="append", default=[], help="この日（YYYY-MM-DD、UTC）を取る。何度でも指定可")
    ap.add_argument("--out", type=Path,
                    help="保存先（初期値は環境変数 MAHJONG_LOGS_DIR、無ければ data/riichilab/archives）")
    args = ap.parse_args(argv)

    entries = load_index()
    if args.list or not (args.days or args.date):
        total = 0
        for e in entries:
            total += e.get("bytes", 0)
            print(f"{e['date']}  4人打ち {e.get('games_4p', '?'):>6} 局  3人打ち {e.get('games_3p', '?'):>6} 局"
                  f"  {e.get('bytes', 0) / 1e6:6.1f} MB")
        print(f"{len(entries)} 日ぶん・合計 {total / 1e6:.0f} MB")
        if not (args.days or args.date):
            print("取るときは --days 1 か --date YYYY-MM-DD を付けてください。")
        return

    want = entries[:args.days] if args.days else []
    by_date = {e["date"]: e for e in entries}
    for d in args.date:
        if d not in by_date:
            sys.exit(f"{d} は一覧にありません（--list で確かめてください）")
        if by_date[d] not in want:
            want.append(by_date[d])

    out = args.out or default_archives_dir()
    out.mkdir(parents=True, exist_ok=True)
    write_atomic(out / "ATTRIBUTION.md", ATTRIBUTION.format(changes="なし（公開されたままの ZIP）"))
    for e in want:
        path, fresh = download(e, out)
        print(f"{e['date']}: {'取りました' if fresh else '取ってあります'} → {path}")


if __name__ == "__main__":
    main()
