"""一時的な測定（計画づくり用）。Miai の J と B が同じ局面で同じ手を選ぶ割合を数える（holojan/loops.md の E6）。

RiichiLab の牌譜（MJAI の JSONL）を、1席ぶんの見え方に直して J と B のセッションに同じ順で流し、
どちらかが手を返した局面ごとに、2つの手（type・pai・consumed・target）が同じかを数える。
南3局・南4局（順位の重みが効きやすい）は別にも数える。牌譜の手をそのまま流すので、局面は両方で同じ。

  python tmp_count/miai_agree.py --bindings $env:MIKIRI_BINDINGS --lib $env:MIKIRI_LIB --model $env:MIKIRI_MODEL `
      --logs <games4p の日のフォルダ> --games 5 --workers 10

--dry-run を付けると mikiri を読まずに、数え方だけを作り物の返事で確かめる。
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from miai_speed import masked, read_events  # noqa: E402

KEYS = ("type", "pai", "consumed", "target")


def act_key(reply):
    if not reply or reply.get("type") in (None, "none"):
        return None
    return tuple((k, tuple(reply[k]) if isinstance(reply.get(k), list) else reply.get(k)) for k in KEYS)


class StubSession:
    """--dry-run 用。自分のツモで打牌を返す。bot が B なら、3回に1回だけ別の牌を返す。"""

    def __init__(self, seat, bot):
        self.seat, self.bot, self.n = seat, bot, 0

    def feed(self, ev):
        if ev.get("type") == "tsumo" and ev.get("actor") == self.seat:
            self.n += 1
            pai = "1m" if (self.bot == "B" and self.n % 3 == 0) else ev["pai"]
            return {"reply": {"type": "dahai", "actor": self.seat, "pai": pai, "tsumogiri": True}}
        return {"reply": {"type": "none"}}

    def close(self):
        pass


def run_one(model, path, seat, dry):
    mk = (lambda b: StubSession(seat, b)) if dry else (lambda b: model.new_mjai_session(seat=seat, bot=b))
    sj, sb = mk("J"), mk("B")
    cnt = {"all": [0, 0], "s34": [0, 0]}   # [一致, 局面]
    late = False
    err = None
    try:
        for ev in read_events(path):
            ev = masked(ev, seat)
            if ev.get("type") == "start_kyoku":
                late = ev.get("bakaze") == "S" and ev.get("kyoku") in (3, 4)
            kj = act_key(sj.feed(ev).get("reply"))
            kb = act_key(sb.feed(ev).get("reply"))
            if kj is None and kb is None:
                continue
            for k in (["all", "s34"] if late else ["all"]):
                cnt[k][1] += 1
                cnt[k][0] += kj == kb
    except Exception as e:   # 牌譜の書き方の違いで止まったら、その席は数えたところまで
        err = f"{Path(path).name} 席{seat}: {str(e)[:120]}"
    finally:
        sj.close()
        sb.close()
    return cnt, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bindings", type=Path)
    ap.add_argument("--lib", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    logs = sorted(p for p in args.logs.iterdir() if p.name.endswith((".json.gz", ".jsonl", ".jsonl.gz")))[:args.games]
    if not logs:
        sys.exit(f"{args.logs} に牌譜がありません")
    model = None
    if not args.dry_run:
        sys.path.insert(0, str(args.bindings))
        from mikiri import MikiriLibrary
        model = MikiriLibrary(args.lib).load_file(args.model)
    jobs = [(p, s) for p in logs for s in range(4)]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        out = list(ex.map(lambda j: run_one(model, j[0], j[1], args.dry_run), jobs))
    tot = {"all": [0, 0], "s34": [0, 0]}
    for cnt, _ in out:
        for k in tot:
            tot[k][0] += cnt[k][0]
            tot[k][1] += cnt[k][1]
    errs = [e for _, e in out if e]
    for k, label in (("all", "全体"), ("s34", "南3局・南4局")):
        same, n = tot[k]
        print(f"{label}: {same:,} / {n:,} 局面で同じ手（{100 * same / max(n, 1):.1f}%）")
    print(f"牌譜 {len(logs)} 局 × 4席、止まった席 {len(errs)}")
    for e in errs[:3]:
        print("  ", e)
    a = 100 * tot["all"][0] / max(tot["all"][1], 1)
    s = 100 * tot["s34"][0] / max(tot["s34"][1], 1)
    print("判定: " + ("97%以上 → J と B を1つの相手として数える" if min(a, s) >= 97
                     else "97%未満 → J と B を別の相手として残す"))


if __name__ == "__main__":
    main()
