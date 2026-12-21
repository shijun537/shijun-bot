"""一時的な確かめ（夜の並べた実行の関所）。条件を満たさなければ 1 で終わり、run_queue をそこで止める。

  python tmp_count/night_check.py imit runs/hj-imit-n1221   # 牌譜モデル: 外した打ち手が0席、best.pt がある、正解率が落ち続けていない
  python tmp_count/night_check.py sp runs/hj-sp-R1-s0 200    # 自己対戦: it_00200.pt がある、最後の評価が読める
"""
import json
import sys
from pathlib import Path


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def check_imit(d):
    d = Path(d)
    rep = json.loads((d / "players.json").read_text(encoding="utf-8"))
    if rep.get("excluded_with_seats"):
        return f"外した打ち手に手本の席があります: {rep['excluded_with_seats']}"
    if not (d / "best.pt").exists():
        return "best.pt がありません"
    acc = [r["valid_acc"] for r in rows(d / "log.jsonl") if "valid_acc" in r]
    if len(acc) < 3:
        return f"確認用データの正解率が {len(acc)} 回しかありません"
    best = max(acc)
    if acc[-1] < best - 0.01 and acc[-2] < best - 0.01 and acc[-3] < best - 0.01:
        return f"正解率が最高 {best:.4f} から落ち続けています（最後の3回 {acc[-3]:.4f} {acc[-2]:.4f} {acc[-1]:.4f}）"
    print(f"牌譜モデル OK: 最高 {best:.4f}、最後 {acc[-1]:.4f}、確認 {len(acc)} 回")
    return None


def check_sp(d, it):
    d = Path(d)
    ck = d / "checkpoints" / f"it_{int(it):05d}.pt"
    if not ck.exists():
        return f"{ck} がありません"
    ev = [r for r in rows(d / "log.jsonl") if r.get("type") == "eval"]
    if not ev:
        return "評価の行がありません"
    print(f"自己対戦 OK: {ck.name}、最後の評価 {json.dumps(ev[-1], ensure_ascii=False)[:300]}")
    return None


def main(argv):
    kind = argv[1]
    err = check_imit(argv[2]) if kind == "imit" else check_sp(argv[2], argv[3])
    if err:
        print("止める: " + err)
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv)
