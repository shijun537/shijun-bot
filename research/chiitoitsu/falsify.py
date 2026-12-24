"""段1.5 の反証: 「七対子寄り」と判定した局面を50個選んで画像にし、Shijun さんに見てもらう用紙を作る。

見る人には、どの打牌を七対子寄りと判定したかは見せない（答えを引っぱらないため）。
各局面で「打ってよい手（いくつでも）」を記号で答えてもらい、七対子寄りの打牌が入っていれば「人でも打つ」と数える。
3割以上が「人でも打つ」なら、結果を読む前に定義を直す（計画 13.5 の段1.5、results.md に先に書いた線）。

  作る:   python research/chiitoitsu/falsify.py make --sample runs/chiitoitsu/sample.jsonl.gz \
              --out runs/chiitoitsu/falsify
  数える: python research/chiitoitsu/falsify.py count --dir runs/chiitoitsu/falsify
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.render import Canvas, discard_letters, draw_position  # noqa: E402

N_POS = 50
PER_PAGE = 10
LINE = 0.30
WIND = {"E": "東", "S": "南", "W": "西", "N": "北"}


def pick(recs, n=N_POS, seed=15):
    """lean の組の "<" の場面のうち、七対子寄りの打牌がある場面から n 個（決まった乱数）。"""
    pool = sorted((r for r in recs if r["set"] == "lean" and r["sub"] == "<" and r["lean"]), key=lambda r: r["id"])
    random.Random(seed).shuffle(pool)
    return pool[:n]


def header_body(r, no):
    seat_wind = "東南西北"[(r["seat"] - r["oya"]) % 4]
    rnd = r["round"]
    head = f"局面 {no}　{WIND.get(rnd[0], rnd[0])}{rnd[1:]}局　自風 {seat_wind}　{r['turn']}巡目　山の残り約 {r['wall']} 枚"
    body = "あなたの打牌の番です。他家の立直はありません。打ってよいと思う手を、記号でいくつでも答えてください。"
    return head, body


def make(args):
    with gzip.open(args.sample, "rt", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    chosen = pick(recs)
    args.out.mkdir(parents=True, exist_ok=True)
    key = []
    pages = [chosen[i:i + PER_PAGE] for i in range(0, len(chosen), PER_PAGE)]
    no = 0
    for pi, page in enumerate(pages, 1):
        cv = Canvas(args.tiles)
        cv.text(f"七対子の判定の確かめ（{pi}/{len(pages)}）", 30, (110, 70, 200))
        for r in page:
            no += 1
            code, under = discard_letters(r["hand"])
            head, body = header_body(r, no)
            draw_position(cv, {"header": head, "body": body, "hand": r["hand"], "rivers": r["rivers"],
                               "melds_others": r.get("melds_others"), "dora": r["dora"], "seat": r["seat"],
                               "reds": r.get("reds"), "letters": under})
            key.append({"no": no, "id": r["id"], "lean": [code[t] for t in r["lean"]],
                        "reg_best": [code[t] for t in r["reg_best"]], "lean_kind": r["lean_kind"]})
        cv.save(args.out / f"falsify-{pi}.png")
    (args.out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(args.out / "answers.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["局面", "打ってよい手（記号をいくつでも。例: A,C）", "ひとこと（任意）"])
        for k in key:
            w.writerow([k["no"], "", ""])
    print(f"{len(key)} 局面を {args.out} に書きました（画像 {len(pages)} 枚、answers.csv、答え合わせ用の key.json）")


def count(args):
    key = {k["no"]: k for k in json.loads((args.dir / "key.json").read_text(encoding="utf-8"))}
    n = human = 0
    rows = []
    with open(args.dir / "answers.csv", encoding="utf-8-sig") as f:
        for row in list(csv.reader(f))[1:]:
            if not row or not row[1].strip():
                continue
            no = int(row[0])
            ok = {x.strip().upper() for x in row[1].replace("、", ",").split(",") if x.strip()}
            hit = bool(ok & set(key[no]["lean"]))
            n += 1
            human += hit
            rows.append((no, key[no]["lean_kind"], hit))
    share = human / n if n else float("nan")
    print(f"答えた局面 {n}、七対子寄りの打牌を「打ってよい」に入れた局面 {human}（{share:.0%}）")
    for kind in ("plain", "value"):
        sub = [h for _, k, h in rows if k == kind]
        if sub:
            print(f"  {kind}: {sum(sub)}/{len(sub)}")
    print("判定: " + ("3割以上なので、結果を読む前に定義を直す" if share >= LINE else "3割未満なので、今の定義のまま進める"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--sample", type=Path, required=True)
    m.add_argument("--tiles", type=Path, help="牌の絵の置き場（省略すると research/chiitoitsu/tiles）")
    m.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("count")
    c.add_argument("--dir", type=Path, required=True)
    args = ap.parse_args(argv)
    make(args) if args.cmd == "make" else count(args)


if __name__ == "__main__":
    main()
