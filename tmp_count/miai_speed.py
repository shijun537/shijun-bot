"""一時的な測定（計画づくり用、マージしない）。Miai（mikiri）の1判断あたりの時間を、PC の CPU で測る。

RiichiLab の牌譜（data/riichilab/games4p/<日付>/*.json.gz、MJAI の JSONL）を、1席ぶんの見え方に直して
mikiri のセッションに1イベントずつ流し、推論が走った呼び出し（frames_consumed > 0）の数と時間を数える。
Miai の返事は使わず、牌譜の手をそのまま流す（速さだけを見るため）。

  python tmp_count/miai_speed.py --bindings ..\\mikiri\\bindings\\python --lib <mikiri_c.dll> `
      --model ..\\miai-weights\\riichi-4p-2612.safetensors --logs data\\riichilab\\games4p\\2026-12-20 --games 5 --workers 1,6,10

--dry-run を付けると mikiri を読まずに、牌譜の読み込みと見え方の直し方だけを確かめる。
"""
import argparse
import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def read_events(path):
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]


def masked(ev, seat):
    """その席から見えない牌を '?' にする（ほかの席の配牌とツモ）。"""
    t = ev.get("type")
    if t == "start_kyoku":
        ev = dict(ev)
        ev["tehais"] = [h if i == seat else ["?"] * len(h) for i, h in enumerate(ev["tehais"])]
    elif t == "tsumo" and ev.get("actor") != seat:
        ev = dict(ev, pai="?")
    return ev


class StubSession:
    """--dry-run 用。自分のツモと、ほかの人の打牌のあとだけ『判断した』ことにする。"""

    def __init__(self, seat):
        self.seat = seat

    def feed(self, ev):
        if ev.get("type") == "tsumo" and ev.get("actor") == self.seat:
            assert ev["pai"] != "?"
            return {"acted": True, "frames_consumed": 1}
        if ev.get("type") == "tsumo":
            assert ev["pai"] == "?"
        if ev.get("type") == "start_kyoku":
            assert all(p == "?" for i, h in enumerate(ev["tehais"]) if i != self.seat for p in h)
        return {"acted": False, "frames_consumed": 1 if ev.get("type") == "dahai" and ev.get("actor") != self.seat else 0}

    def close(self):
        pass


def run_one(model, bot, path, seat, dry):
    sess = StubSession(seat) if dry else model.new_mjai_session(seat=seat, bot=bot)
    frames = calls = 0
    t_inf = 0.0
    err = None
    try:
        for ev in read_events(path):
            ev = masked(ev, seat)
            t0 = time.perf_counter()
            res = sess.feed(ev)
            dt = time.perf_counter() - t0
            f = int(res.get("frames_consumed", 0) or 0)
            if f:
                frames += f
                calls += 1
                t_inf += dt
    except Exception as e:   # 牌譜の書き方の違いで止まったら、その席は数えたところまで
        err = f"{Path(path).name} 席{seat}: {str(e)[:120]}"
    finally:
        sess.close()
    return frames, calls, t_inf, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bindings", type=Path, help="mikiri の bindings/python のフォルダ")
    ap.add_argument("--lib", type=Path, help="ビルドした mikiri_c の .dll / .so")
    ap.add_argument("--model", type=Path, help="riichi-4p-2612.safetensors など")
    ap.add_argument("--bot", default="B")
    ap.add_argument("--logs", type=Path, required=True, help="牌譜（.json.gz）のフォルダ")
    ap.add_argument("--games", type=int, default=5, help="使う局（半荘）の数。1局を4席ぶん流す")
    ap.add_argument("--workers", default="1,6,10", help="同時に流すセッションの数（カンマ区切り）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    logs = sorted(p for p in args.logs.iterdir() if p.name.endswith((".json.gz", ".jsonl", ".jsonl.gz")))[:args.games]
    if not logs:
        sys.exit(f"{args.logs} に牌譜がありません")
    model = None
    if not args.dry_run:
        sys.path.insert(0, str(args.bindings))
        from mikiri import MikiriLibrary
        lib = MikiriLibrary(args.lib)
        model = lib.load_file(args.model)
        print(f"Miai: {args.model.name}、ボット {args.bot}、牌譜 {len(logs)} 局 × 4席")

    jobs = [(p, s) for p in logs for s in range(4)]
    for w in [int(x) for x in args.workers.split(",") if x.strip()]:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=w) as ex:
            out = list(ex.map(lambda j: run_one(model, args.bot, j[0], j[1], args.dry_run), jobs))
        wall = time.perf_counter() - t0
        frames = sum(o[0] for o in out)
        calls = sum(o[1] for o in out)
        t_inf = sum(o[2] for o in out)
        errs = [o[3] for o in out if o[3]]
        per_seat = frames / len(jobs)
        print(f"同時 {w:2d}: {wall:7.1f} 秒、推論 {frames:,} 回（1席1半荘 {per_seat:.0f} 回）、"
              f"全体で {frames / wall:,.0f} 回/秒、1回 {1000 * t_inf / max(calls, 1):.1f} ms（1本あたり）、止まった席 {len(errs)}")
        for e in errs[:3]:
            print("  ", e)
        # 自己対戦の1回（64半荘・256席）のうち 20% が Miai の席なら、約51席ぶんの推論が足される
        extra = 51 * per_seat / max(frames / wall, 1e-9)
        print(f"         → 自己対戦の1回（Miai の席 20%）で Miai の推論は約 {extra:.0f} 秒（同時 {w} 本のとき）")


if __name__ == "__main__":
    main()
