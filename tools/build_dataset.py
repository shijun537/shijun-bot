"""download_archives.py で取った ZIP から、4人打ちの牌譜を学習に使える形に取り出す。

  python tools/build_dataset.py                       data/riichilab/archives/*.zip を全部
  python tools/build_dataset.py --check 20            取り出したうち20局を RiichiEnv で再生して確かめる
  python tools/build_dataset.py --export-steps 1000   判断の場面を1000件、pxr に渡せる形で書き出す（お試し用）

出力（data/riichilab/games4p/。Git に入りません）:
  <日付>/<game_id>.json.gz   1局1ファイル、gzip の MJAI JSONL。Mortal の学習コードが読む形と同じです
  <日付>/games.json          ZIP に入っていた対局の情報（席ごとのボットID・持ち点・順位）があれば、そのまま写す
  manifest.json              何局取り出したか、何を飛ばしたか
  ATTRIBUTION.md             出典（CC BY 4.0）
  steps-sample.jsonl         --export-steps を付けたとき。1行に {"seat", "obs", "action"}

ZIP の中の並び方は、公式の説明に細かく書かれていないため決め打ちしていません。
中のファイルを1つずつ見て、MJAI の JSONL（gzip でも可）を対局ごとに切り分けて使います。
最初に1日ぶんで試し、manifest.json の数が一覧の games_4p と大きくずれていないか確かめてください。

判断の場面を全部書き出すと、1局で約800場面・1場面約3.7KB になり、1日ぶんで数十GBになります。
学習のときは牌譜から場面をその場で作る（iter_decisions を使う）のが現実的です。
"""

import argparse
import glob
import gzip
import json
import os
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from riichilab_data import (  # noqa: E402
    ATTRIBUTION, CC_BY_SINCE, default_archives_dir, is_complete, players_of, read_events, write_atomic,
)

LOG_SUFFIXES = (".jsonl", ".jsonl.gz", ".json.gz", ".mjson", ".mjson.gz", ".log", ".log.gz")
META_NAMES = ("games.json",)


def split_games(events):
    """start_game ごとに切り分ける（1ファイルに何局入っていても扱えるように）。"""
    games, cur = [], None
    for e in events:
        if e.get("type") == "start_game":
            cur = [e]
            games.append(cur)
        elif cur is not None:
            cur.append(e)
    return games


def iter_zip_games(zip_path):
    """ZIP の中の牌譜を (名前, イベントの list) で1局ずつ返す。games.json は ("META", 中身)。"""
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = info.filename
            base = name.rsplit("/", 1)[-1]
            if base in META_NAMES:
                yield "META", z.read(info)
                continue
            if not base.endswith(LOG_SUFFIXES):
                continue
            stem = base.split(".", 1)[0]
            games = split_games(read_events(z.read(info)))
            for i, g in enumerate(games):
                yield (stem if len(games) == 1 else f"{stem}-{i}"), g


def extract(zip_path, out_dir):
    """1つの ZIP から4人打ちの完全な牌譜だけを書き出し、数を返す。"""
    date = Path(zip_path).name[:10]
    if date < CC_BY_SINCE:
        raise ValueError(f"{zip_path}: {CC_BY_SINCE} より前の牌譜は使いません（CC BY 4.0 の対象外）")
    day = out_dir / date
    day.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    for name, payload in iter_zip_games(zip_path):
        if name == "META":
            write_atomic(day / "games.json", payload)
            counts["games_json"] += 1
            continue
        if not is_complete(payload):
            counts["incomplete"] += 1
            continue
        n = players_of(payload)
        if n != 4:
            counts[f"skipped_{n}p"] += 1
            continue
        body = "".join(json.dumps(e, ensure_ascii=False, separators=(",", ":")) + "\n" for e in payload)
        path = day / f"{name}.json.gz"
        if not path.exists():
            write_atomic(path, gzip.compress(body.encode("utf-8"), mtime=0))
        counts["games_4p"] += 1
    return date, counts


def _kyokus(path):
    """1局の牌譜を RiichiEnv（天鳳ルール）で読み、局（Kyoku）の list を返す。"""
    from riichienv import MjaiReplay

    data = Path(path).read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    fd, tmp = tempfile.mkstemp(suffix=".jsonl")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return list(MjaiReplay.from_jsonl(tmp, rule="tenhou").take_kyokus())
    finally:
        os.unlink(tmp)


def final_ranks(kyokus):
    """半荘の最終順位（席ごとに 0=1位 〜 3=4位）。同点は席の若い方を上にする（天鳳と同じ）。"""
    last = kyokus[-1]
    scores = list(last.game_end_scores or last.end_scores)
    order = sorted(range(4), key=lambda s: (-scores[s], s))
    ranks = [0] * 4
    for r, s in enumerate(order):
        ranks[s] = r
    return ranks


def iter_decisions(path, seats=range(4), with_labels=False):
    """1局の牌譜から、判断の場面を (席, Observation, Action) で順に返す。

    Observation は bot.py がサーバーから受け取るものと同じ RiichiEnv の形なので、
    pxr-mahjong への入力や、教師あり学習の (入力, 正解の手) の組にそのまま使えます。
    天鳳ルール（rule="tenhou"）で再生します。

    with_labels=True のときは (席, Observation, Action, 最終順位, その局の収支) を返します。
    最終順位は 0=1位 〜 3=4位、収支はその席の局の終わりの持ち点 − 局の始まりの持ち点（点）。
    """
    kyokus = _kyokus(path)
    ranks = final_ranks(kyokus) if with_labels and kyokus else None
    for kyoku in kyokus:
        start, end = list(kyoku.scores), list(kyoku.end_scores)
        for seat in seats:
            for obs, act in kyoku.steps(seat):
                if with_labels:
                    yield seat, obs, act, ranks[seat], end[seat] - start[seat]
                else:
                    yield seat, obs, act


def check_games(paths):
    """牌譜を RiichiEnv で再生し、判断の場面の数と、再生できなかった局を返す。"""
    steps, failed = 0, []
    for p in paths:
        try:
            steps += sum(1 for _ in iter_decisions(p))
        except Exception as e:
            failed.append((p.name, str(e)[:200]))
    return steps, failed


def export_steps(paths, out_path, limit):
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for p in paths:
            for seat, obs, act in iter_decisions(p):
                f.write(json.dumps({"game": p.name.split(".")[0], "seat": seat,
                                    "obs": obs.serialize_to_base64(), "action": json.loads(act.to_mjai())}) + "\n")
                n += 1
                if n >= limit:
                    return n
    return n


def expand_zips(paths):
    """ZIP の指定を広げる。PowerShell は F:\\mahjong-logs\\*.zip の * を広げずに渡すので、ここで広げる。"""
    out = []
    for p in paths:
        hits = sorted(glob.glob(str(p))) if glob.has_magic(str(p)) else [str(p)]
        out.extend(Path(h) for h in hits)
    return out


def main(argv=None):
    root = Path(__file__).resolve().parents[1] / "data" / "riichilab"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zips", nargs="*", type=Path, help="ZIP（省略すると --archives の中の *.zip を全部）")
    ap.add_argument("--archives", type=Path,
                    help="ZIP の置き場所（初期値は環境変数 MAHJONG_LOGS_DIR、無ければ data/riichilab/archives）")
    ap.add_argument("--out", type=Path, default=root / "games4p", help="保存先")
    ap.add_argument("--check", type=int, default=0, help="この数の局を RiichiEnv で再生して確かめる")
    ap.add_argument("--export-steps", type=int, default=0, help="判断の場面をこの数だけ書き出す")
    args = ap.parse_args(argv)

    archives = args.archives or default_archives_dir()
    zips = expand_zips(args.zips) if args.zips else sorted(archives.glob("*.zip"))
    if not zips and not (args.check or args.export_steps):
        sys.exit("ZIP がありません。先に python tools/download_archives.py --days 1 を実行してください。")
    args.out.mkdir(parents=True, exist_ok=True)

    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for z in zips:
        date, counts = extract(z, args.out)
        manifest[date] = dict(counts)
        print(f"{date}: " + "・".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if zips:
        write_atomic(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
        write_atomic(args.out / "ATTRIBUTION.md", ATTRIBUTION.format(
            changes="ZIP から4人打ちの対局だけを取り出し、1局1ファイルの gzip JSONL に分けた（中身のイベントは変えていない）"))

    games = sorted(args.out.glob("*/*.json.gz"))
    if args.check:
        steps, failed = check_games(games[:args.check])
        ok = min(args.check, len(games)) - len(failed)
        print(f"再生の確認: {ok} 局を再生でき、判断の場面は {steps} 件でした。")
        for name, err in failed:
            print(f"  再生できなかった局: {name}（{err}）")
    if args.export_steps:
        n = export_steps(games, args.out / "steps-sample.jsonl", args.export_steps)
        print(f"判断の場面 {n} 件を {args.out / 'steps-sample.jsonl'} に書き出しました。")


if __name__ == "__main__":
    main()
