"""学習を始めるとき、何を使って学んだかを --out の run-record.json に書き残す。

書くもの（1回始めるごとに runs に1件足す。--resume や --init で同じ --out に続けても前の記録は消えない）:
  - 始めた時刻、命令そのもの（sys.argv）、解釈した引数、作業フォルダ
  - コードの版（git のコミットと、手元に変更があったか）、Python と PyTorch の版
  - 牌譜の学習: 読んだ日付のフォルダごとに、局数・大きさ・学習と確認の内訳・games.json の大きさと SHA-256、
    読んだファイル全体の指紋（相対パスと大きさの一覧の SHA-256）
  - 出発点の重み（--init）と、自己対戦の相手の重み（opponent_pool）: パス・大きさ・SHA-256。
    その重みのフォルダに run-record.json があれば、そこに書かれた牌譜の日付も写す（自己対戦のモデルが、
    どの日の牌譜から始まったかを1つのファイルで追えるように）

牌譜の日付が CC BY 4.0 になる前（tools/riichilab_data.py の CC_BY_SINCE より前）なら、学習を始めずに止める。

この記録は乱数も学習の中身も変えない（ファイルの大きさと SHA-256 を読むだけ）。
"""

import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from riichilab_data import CC_BY_SINCE  # noqa: E402

RECORD_NAME = "run-record.json"
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git_info(root=ROOT):
    """{"commit", "dirty"}。git が無い・リポジトリでないときは None を入れる。"""
    def run(*a):
        return subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, timeout=30,
                              check=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _day_of(path, data_dir):
    parts = Path(path).relative_to(data_dir).parts
    return parts[0] if len(parts) > 1 else "."


def data_record(data_dir, files, train_files=(), valid_files=()):
    """読んだ牌譜を日付のフォルダごとにまとめる。files は学習で読む *.json.gz の一覧そのもの。"""
    data_dir = Path(data_dir)
    train_set, valid_set = {str(p) for p in train_files}, {str(p) for p in valid_files}
    days, finger = {}, hashlib.sha256()
    for p in sorted(files, key=lambda q: Path(q).relative_to(data_dir).as_posix()):
        rel = Path(p).relative_to(data_dir).as_posix()
        size = Path(p).stat().st_size
        finger.update(f"{rel}\t{size}\n".encode())
        d = days.setdefault(_day_of(p, data_dir), {"games": 0, "bytes": 0, "train": 0, "valid": 0})
        d["games"] += 1
        d["bytes"] += size
        d["train"] += str(p) in train_set
        d["valid"] += str(p) in valid_set
    for day, d in days.items():
        gj = data_dir / day / "games.json"
        d["games_json"] = ({"bytes": gj.stat().st_size, "sha256": sha256_file(gj)} if gj.is_file() else None)
    dated = sorted(k for k in days if DATE_RE.match(k))
    return {
        "dir": str(data_dir),
        "dir_resolved": str(data_dir.resolve()),
        "games": sum(d["games"] for d in days.values()),
        "first_date": dated[0] if dated else None,
        "last_date": dated[-1] if dated else None,
        "dates": {k: days[k] for k in sorted(days)},
        "undated_folders": sorted(k for k in days if not DATE_RE.match(k)),
        "cc_by_since": CC_BY_SINCE,
        "before_cc_by": [k for k in dated if k < CC_BY_SINCE],
        "fingerprint_sha256": finger.hexdigest(),
    }


def check_license(rec):
    """CC BY 4.0 になる前の日付を読もうとしていれば、理由を出して止める。"""
    if rec["before_cc_by"]:
        sys.exit(f"{rec['cc_by_since']} より前の牌譜があります（{', '.join(rec['before_cc_by'])}）。"
                 f"この日付の牌譜は CC BY 4.0 ではないので学習に使いません。{rec['dir']} から外してください。")
    if rec["undated_folders"]:
        print(f"注意: 日付で無いフォルダの牌譜があります（{', '.join(rec['undated_folders'])}）。"
              f"いつの牌譜か記録から確かめられません")


def model_record(path):
    """重みのファイルを1つ記録する。同じフォルダに run-record.json があれば、その牌譜の日付も写す。"""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "exists": False}
    rec = {"path": str(p), "path_resolved": str(p.resolve()), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
    up = p.parent / RECORD_NAME
    if not up.is_file() and p.parent.name == "checkpoints":
        up = p.parent.parent / RECORD_NAME
    if up.is_file():
        try:
            runs = json.loads(up.read_text(encoding="utf-8")).get("runs", [])
        except (OSError, ValueError):
            runs = []
        rec["record"] = str(up)
        rec["data_dates"] = sorted({day for r in runs for day in ((r.get("data") or {}).get("dates") or {})}
                                   | {day for r in runs for day in (r.get("init") or {}).get("data_dates", [])})
    else:
        rec["record"] = None    # この重みを作った学習の記録が無い（記録を始める前の重み）
    return rec


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    return str(o)


def write_run_record(out, kind, args, data=None, init=None, models=(), config=None):
    """out/run-record.json の runs に1件足して、書いたパスを返す。"""
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {
        "kind": kind,
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": list(sys.argv),
        "args": _jsonable(args),
        "cwd": str(Path.cwd()),
        "git": git_info(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "data": data,
        "init": model_record(init),
    }
    if models:
        rec["models"] = [model_record(m) for m in models]
    if config is not None:
        rec["config"] = _jsonable(config)
    path = out / RECORD_NAME
    doc = {"runs": []}
    if path.is_file():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            path.replace(out / f"{RECORD_NAME}.broken-{int(time.time())}")
    doc.setdefault("runs", []).append(rec)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def summary(rec):
    """1行の説明（画面に出す用）。"""
    if not rec:
        return ""
    days = [k for k in rec["dates"] if DATE_RE.match(k)]
    return (f"牌譜 {rec['games']:,} 局、日付 {rec['first_date']}〜{rec['last_date']}（{len(days)} 日）")
