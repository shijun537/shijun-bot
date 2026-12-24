"""ベンチマーク A の七対子 v1（R2・D3・E2・E3・R1a、各10問＋対5問）の問の候補を牌譜から拾い、答えの用紙を作る。

答え（人の答え）は付けない。ここで作るのは「試験の組の、牌譜から拾う問」の下書き。
手で作る問は Shijun さんが作る（拾う決まりを書いた私が作ると、決まりが通るかを測るだけになるため）。
牌譜で実際に打たれた手は key.json にだけ書き、用紙には出さない。

型（chiitoitsu-decisions-20261224.md の 4.3）:
  D3   面子2つと対子4組。通常の手は一向聴、七対子は二向聴            対: 対子3組で通常の手が近い（D0 の形）
  E2   七対子の一〜二向聴、浮き牌は各1枚以下しか残らず、順子の受けは生きている（向聴戻し）  対: 浮き牌がまだ残る
  E3   序盤、役の無い么九牌・客風の対子が3つ以上で、他家がその牌を切った（ポンか）  対: 対子が中張牌ばかり
  R1a  七対子の聴牌、山の残り20枚以下、待ちが2枚以上残る、子、ラスでない（立直か黙聴か）  対: 6巡目まで
  R2   オーラス（南4局）、子でラス目、七対子の聴牌。黙聴の和了では着順が変わらず、立直なら上がりうる  対: 黙聴でも上がる

  拾う:   python research/chiitoitsu/bench.py mine --games-dir data/riichilab/games4p --since 2026-12-21 \
              --exclude runs/chiitoitsu/sample.jsonl.gz --out runs/chiitoitsu/bench-candidates.jsonl.gz
  用紙:   python research/chiitoitsu/bench.py sheet --candidates runs/chiitoitsu/bench-candidates.jsonl.gz \
              --out runs/chiitoitsu/bench-v1
  手で作る問: python research/chiitoitsu/bench.py custom --spec <問の書き出し.jsonl> \
              --out runs/chiitoitsu/bench-v1-hand
     1行に1問の JSON。例（R2）:
     {"type": "R2", "kind": "main", "round": "S4", "oya": 0, "seat": 3, "turn": 12, "wall": 22,
      "scores": [40000, 30000, 18000, 11000], "hand": "1144m2299p77s55z3s", "discarded": "8p", "dora": ["2s"],
      "rivers": [["9m", "1p"], [], [], []]}
     hand は 123m456p789s1234567z の書き方（z は 1東 2南 3西 4北 5白 6發 7中）。rivers・melds_others は牌の名前（"1m"・"5z" など）の並び
     （席0〜3、立直の宣言牌は "5m*"）。D3・E2 は hand が14枚、R1a・R2 は打牌のあとの13枚（discarded に切った牌）、
     E3 は13枚で called_tile と from（切った席）を書く。R2 は「黙聴で着順が変わらず、立直で上がる」かを計算して表示する。
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.chiitoitsu.replay import game_id, read_events, red_kinds, walk, yakuhai_of  # noqa: E402
from research.chiitoitsu.routes import (YAOCHU, chiitoi_shanten, classify, pair_count,  # noqa: E402
                                        regular_shanten)
from tileeff.tiles import mjai_to_tile  # noqa: E402

PLAN = {"D3": (10, 5), "E2": (10, 5), "E3": (10, 5), "R1a": (10, 5), "R2": (10, 5)}
SIMPLES = set(range(34)) - set(YAOCHU)

# ---- 点数（子の七対子。25符。満貫から上は符に関係なし）
KO_RON = {1: 0, 2: 1600, 3: 3200, 4: 6400, 5: 8000}
KO_TSUMO = {2: (400, 800), 3: (800, 1600), 4: (1600, 3200), 5: (2000, 4000)}


def ko_value(han):
    """子の和了の (ロンの点, ツモの (子の払い, 親の払い))。"""
    if han >= 13:
        return 32000, (8000, 16000)
    if han >= 11:
        return 24000, (6000, 12000)
    if han >= 8:
        return 16000, (4000, 8000)
    if han >= 6:
        return 12000, (3000, 6000)
    h = min(han, 5)
    return KO_RON[h], KO_TSUMO[h]


def chiitoi_han(hand14, dora, n_red):
    """七対子の翻（2）＋ドラ・赤＋断么九＋混一色（門前3）・清一色（門前6）。リーチ・ツモ・裏は呼ぶ側で足す。"""
    han = 2 + sum(hand14[d] for d in dora) + n_red
    tiles = [t for t in range(34) if hand14[t]]
    if all(t in SIMPLES for t in tiles):
        han += 1
    suits = {t // 9 for t in tiles if t < 27}
    if len(suits) == 1:
        han += 6 if all(t < 27 for t in tiles) else 3
    return han


def place_of(scores, seat):
    order = sorted(range(4), key=lambda x: (-scores[x], x))
    return order.index(seat) + 1


def outcomes(scores, seat, oya, han, honba, kyotaku, riichi, tops=None):
    """子が和了ったときの最終の着順を、和了の形ごとに返す: {"ron_from_<席>" / "tsumo": 着順}。

    tops に list を渡すと、和了の形ごとの「和了ったあとのトップの点数」を足していく（半荘が終わるかの確かめ用）。
    """
    out = {}
    sc0 = list(scores)
    if riichi:
        sc0[seat] -= 1000
    pot = kyotaku * 1000 + (1000 if riichi else 0)
    for src in range(4):
        if src == seat:
            continue
        ron, _ = ko_value(han)
        sc = list(sc0)
        sc[seat] += ron + 300 * honba + pot
        sc[src] -= ron + 300 * honba
        out[f"ron_from_{src}"] = place_of(sc, seat)
        if tops is not None:
            tops.append(max(sc))
    _, (ko, oy) = ko_value(han + 1)          # 門前ツモ
    sc = list(sc0)
    for s in range(4):
        if s == seat:
            continue
        pay = (oy if s == oya else ko) + 100 * honba
        sc[s] -= pay
        sc[seat] += pay
    sc[seat] += pot
    out["tsumo"] = place_of(sc, seat)
    if tops is not None:
        tops.append(max(sc))
    return out


def r2_check(scores, seat, oya, hand13, wait, dora, n_red, honba, kyotaku):
    """(黙聴のどの和了でも着順が変わらないか, 立直（裏ドラ0か2翻）で上がる和了があるか)。"""
    h14 = list(hand13)
    h14[wait] += 1
    han = chiitoi_han(h14, dora, n_red)
    dama = outcomes(scores, seat, oya, han, honba, kyotaku, False)
    up = False
    for ura in (0, 2):
        r = outcomes(scores, seat, oya, han + 1 + ura, honba, kyotaku, True)
        up = up or any(p < 4 for p in r.values())
    return all(p == 4 for p in dama.values()), up, han


def chiitoi_wait(hand13):
    """七対子の聴牌（6対子＋1枚）なら待ちの牌、そうでなければ None。"""
    if pair_count(hand13) == 6 and sum(1 for c in hand13 if c == 1) == 1 and max(hand13) <= 2:
        return next(t for t in range(34) if hand13[t] == 1)
    return None


def _base(k, seat, gid, ky):
    return {"g": gid, "ky": ky, "seat": seat, "oya": k.oya, "round": k.round, "turn": k.discards[seat] + 1,
            "wall": k.wall, "scores": k.start.get("scores"), "honba": k.start.get("honba", 0),
            "kyotaku": k.start.get("kyotaku", 0), "place": (k.place or [None] * 4)[seat],
            "rivers": [list(r) for r in k.river_seq], "melds_others": [list(m) for m in k.meld_tiles],
            "dora": sorted(set(k.dora)), "reds": red_kinds(k, seat)}


def others_riichi(k, seat):
    return any(k.riichi[s] or k.declaring[s] for s in range(4) if s != seat)


def mine_game(events, gid=""):
    """1半荘から型ごとの候補を返す。"""
    out = []
    pending = []     # E3: 他家の打牌のあと、次のイベントでポンしたかを見る
    for k, ky, e in walk(events):
        t = e.get("type")
        for c in pending:
            c["observed"] = "pon" if (t == "pon" and e.get("actor") == c["seat"]) else "pass"
            out.append(c)
        pending = []
        if t != "dahai":
            continue
        a = e["actor"]
        tile = mjai_to_tile(e["pai"])
        # E3: 他家の打牌に対するポンの判断
        for s in range(4):
            if s == a or k.hidden[s] or k.riichi[s] or k.melds[s] or k.discards[s] > 6 or others_riichi(k, s):
                continue
            h = k.hands[s]
            if sum(h) != 13 or h[tile] < 2:
                continue
            yak = yakuhai_of(k, s)
            plain_yao = [x for x in range(34) if h[x] >= 2 and x in YAOCHU and x not in yak]
            simple_pairs = [x for x in range(34) if h[x] >= 2 and x in SIMPLES]
            if tile in plain_yao and len(plain_yao) >= 3:
                kind = "main"
            elif tile in SIMPLES and len(simple_pairs) >= 3 and len(plain_yao) <= 1:
                kind = "contrast"
            else:
                continue
            pending.append({**_base(k, s, gid, ky), "type": "E3", "kind": kind, "hand": list(h),
                            "called_tile": tile, "from": a})
        if k.hidden[a] or k.melds[a] or k.riichi[a] or others_riichi(k, a):
            continue
        hand = k.hands[a]
        if sum(hand) != 14 or min(hand) < 0:
            continue
        # R1a・R2: 打牌のあと七対子の聴牌（立直の宣言の打牌を含む）
        h13 = list(hand)
        h13[tile] -= 1
        wait = chiitoi_wait(h13)
        if wait is not None and regular_shanten(h13) > 0:
            left = 4 - h13[wait] - k.visible[wait] - (1 if tile == wait else 0)
            base = {**_base(k, a, gid, ky), "hand": h13, "discarded": tile, "wait": wait, "wait_left": left,
                    "observed": "riichi" if k.declaring[a] else "dama"}
            if a != k.oya and k.place and k.place[a] != 4 and left >= 2:
                if k.wall <= 20:
                    out.append({**base, "type": "R1a", "kind": "main"})
                elif k.discards[a] + 1 <= 6:
                    out.append({**base, "type": "R1a", "kind": "contrast"})
            if k.round == "S4" and a != k.oya and k.place and k.place[a] == 4 and k.start.get("scores"):
                same, up, han = r2_check(k.start["scores"], a, k.oya, h13, wait, k.dora,
                                         len(red_kinds(k, a)), k.start.get("honba", 0), k.start.get("kyotaku", 0))
                if up:
                    out.append({**base, "type": "R2", "kind": "main" if same else "contrast", "han_dama": han})
        # D3・E2: 打牌の判断
        pairs = pair_count(hand)
        if pairs < 3:
            continue
        vis = [min(v, 4 - h) for v, h in zip(k.visible, hand)]
        c = classify(list(hand), vis)
        rows = c.pop("rows")
        rec = {**_base(k, a, gid, ky), "hand": list(hand), "observed": tile, "classify": c}
        if pairs == 4 and c["reg_sh14"] == 1 and c["chi_sh14"] == 2 and c["lean"]:
            out.append({**rec, "type": "D3", "kind": "main"})
        elif pairs == 3 and c["reg_sh14"] in (1, 2) and c["side"]:
            out.append({**rec, "type": "D3", "kind": "contrast"})
        if pairs >= 4 and c["chi_sh14"] in (1, 2) and k.discards[a] + 1 <= 12:
            singles = [x for x in range(34) if hand[x] == 1]
            left = {x: 4 - hand[x] - vis[x] for x in singles}
            pair_breaks = [r for r in rows if hand[r["tile"]] >= 2]
            alive = max((r["reg_uk"] for r in pair_breaks), default=0) >= 8
            if singles and alive and all(v <= 1 for v in left.values()):
                out.append({**rec, "type": "E2", "kind": "main"})
            elif singles and all(v >= 2 for v in left.values()):
                out.append({**rec, "type": "E2", "kind": "contrast"})
    return out


def _work(path):
    try:
        ev = read_events(path)
        gid = game_id(ev, path)
        rows = mine_game(ev, gid)
        for r in rows:
            r["file"] = str(path)
            r["id"] = f"{r['type']}:{gid}:{r['ky']}:{r['seat']}:{r['turn']}"
        return rows
    except Exception:  # 1局の読み込み失敗で全体を止めない
        return []


def mine(args):
    files = sorted(p for p in args.games_dir.glob("*/*.json.gz") if p.parent.name >= args.since)
    if args.limit_games:
        files = files[:args.limit_games]
    exclude_games = set()
    if args.exclude:
        with gzip.open(args.exclude, "rt", encoding="utf-8") as f:
            exclude_games = {json.loads(line)["g"] for line in f}
    n, count = 0, {}
    with gzip.open(args.out, "wt", encoding="utf-8") as fo, ProcessPoolExecutor(args.workers) as ex:
        for rows in ex.map(_work, files, chunksize=16):
            for r in rows:
                if r["g"] in exclude_games:      # 測りの場面と同じ半荘は使わない
                    continue
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
                count[(r["type"], r["kind"])] = count.get((r["type"], r["kind"]), 0) + 1
    print(f"候補 {n} 件を {args.out} に書きました:", {f"{a}/{b}": v for (a, b), v in sorted(count.items())})


def select(cands, seed=0):
    """型・本問/対ごとに決まった乱数で選ぶ。1つの型で同じ半荘から2問は取らない。"""
    chosen = []
    for typ, (n_main, n_con) in PLAN.items():
        for kind, n in (("main", n_main), ("contrast", n_con)):
            pool = sorted((c for c in cands if c["type"] == typ and c["kind"] == kind), key=lambda c: c["id"])
            random.Random(f"{seed}:{typ}:{kind}").shuffle(pool)
            used = set()
            for c in pool:
                if c["g"] in used:
                    continue
                used.add(c["g"])
                chosen.append(c)
                if sum(1 for x in chosen if x["type"] == typ and x["kind"] == kind) >= n:
                    break
    return chosen


WIND = {"E": "東", "S": "南", "W": "西", "N": "北"}
SEATS = ("自分", "下家", "対面", "上家")


def situation(c):
    sw = "東南西北"[(c["seat"] - c["oya"]) % 4]
    r = c["round"]
    sc = c.get("scores") or []
    pts = "　".join(f"{SEATS[i]} {sc[(c['seat'] + i) % 4]}" for i in range(4)) if len(sc) == 4 else ""
    extra = f"　本場 {c['honba']}・供託 {c['kyotaku']}" if c.get("honba") or c.get("kyotaku") else ""
    return (f"{WIND.get(r[0], r[0])}{r[1:]}局　自風 {sw}　{c['turn']}巡目　山の残り約 {c['wall']} 枚{extra}",
            f"局の始めの点数: {pts}" if pts else "")


def question(c, no):
    from research.chiitoitsu.render import discard_letters, tile_ja
    head, pts = situation(c)
    head = f"問 {no}　" + head
    q = {"header": head, "hand": c["hand"], "rivers": c["rivers"], "melds_others": c["melds_others"],
         "dora": c["dora"], "seat": c["seat"], "reds": c.get("reds")}
    if c["type"] in ("D3", "E2"):
        code, under = discard_letters(c["hand"])
        q["letters"] = under
        q["body"] = pts + "\nあなたの打牌の番です。他家の立直はありません。何を切りますか。"
        q["choices"] = {v: tile_ja(t) for t, v in code.items()}
    elif c["type"] == "E3":
        who = SEATS[(c["from"] - c["seat"]) % 4]
        q["body"] = pts + f"\n{who}が{tile_ja(c['called_tile'])}を切りました。ポンしますか。"
        q["options"] = "A ポン　　B スルー"
        q["choices"] = {"A": "ポン", "B": "スルー"}
    else:
        q["body"] = (pts + f"\n{tile_ja(c['discarded'])}を切って、七対子の{tile_ja(c['wait'])}単騎で聴牌しました。"
                     f"{tile_ja(c['wait'])}は見えていない分であと{c['wait_left']}枚です。")
        if c["type"] == "R2":
            q["body"] += "\nこの局で和了ると半荘が終わります。"
        q["body"] += "\n立直しますか。"
        q["options"] = "A 立直　　B 黙聴"
        q["choices"] = {"A": "立直", "B": "黙聴"}
    return q


def sheet(args):
    from research.chiitoitsu.render import Canvas, draw_position
    with gzip.open(args.candidates, "rt", encoding="utf-8") as f:
        cands = [json.loads(line) for line in f]
    chosen = select(cands, args.seed)
    rnd = random.Random(f"{args.seed}:order")
    rnd.shuffle(chosen)                 # 本問と対を混ぜる（並びで答えが分からないように）
    args.out.mkdir(parents=True, exist_ok=True)
    key, per_page = [], 8
    for pi in range(0, len(chosen), per_page):
        cv = Canvas(args.tiles)
        cv.text(f"七対子の場面集 v1（{pi // per_page + 1}/{(len(chosen) + per_page - 1) // per_page}）", 30,
                (110, 70, 200))
        cv.text("正解ではなく、ふだん自分がどう打つかで答えてください。第1候補・打ってよい手（いくつでも）・迷いの大きさを用紙に書きます。",
                18, (90, 90, 110))
        for i, c in enumerate(chosen[pi:pi + per_page], pi + 1):
            q = question(c, i)
            draw_position(cv, q)
            key.append({"no": i, "id": c["id"], "type": c["type"], "kind": c["kind"], "choices": q["choices"],
                        "observed": c.get("observed"), "file": c.get("file")})
        cv.save(args.out / f"bench-v1-{pi // per_page + 1}.png")
    kp = args.out / "key.json"
    kp.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    qp = args.out / "questions.jsonl"
    qp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chosen), encoding="utf-8")
    with open(args.out / "answers.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["問", "第1候補（記号1つ）", "打ってよい手（記号をいくつでも。例: A,C）",
                    "迷い（1 迷わない / 2 少し / 3 かなり）", "ほかの可能性（任意）"])
        for k in key:
            w.writerow([k["no"], "", "", "", ""])
    sha = hashlib.sha256(qp.read_bytes()).hexdigest()
    (args.out / "SHA256.txt").write_text(f"questions.jsonl {sha}\n", encoding="utf-8")
    count = {}
    for c in chosen:
        count[(c["type"], c["kind"])] = count.get((c["type"], c["kind"]), 0) + 1
    print(f"{len(chosen)} 問を {args.out} に書きました:", {f"{a}/{b}": v for (a, b), v in sorted(count.items())})
    print(f"questions.jsonl の SHA-256: {sha}（results.md に書く）")
    short = [f"{t}/{k}" for t, (nm, nc) in PLAN.items() for k, n in (("main", nm), ("contrast", nc))
             if count.get((t, k), 0) < n]
    if short:
        print("足りない型（手で作る問で補う）:", short)


def _tile(name):
    from tileeff.tiles import parse_tiles
    t = parse_tiles(name.rstrip("*"))
    if len(t) != 1:
        raise ValueError(f"牌の名前が読めません: {name}")
    return t[0]


def from_spec(d):
    """手で書いた1問を、拾った候補と同じ形にする。"""
    from tileeff.tiles import parse_hand
    c = {"g": d.get("id", "hand"), "ky": 0, "seat": d["seat"], "oya": d["oya"], "round": d["round"],
         "turn": d["turn"], "wall": d["wall"], "scores": d.get("scores"), "honba": d.get("honba", 0),
         "kyotaku": d.get("kyotaku", 0), "type": d["type"], "kind": d.get("kind", "main"),
         "hand": parse_hand(d["hand"]), "dora": [_tile(x) for x in d.get("dora", [])],
         "reds": [_tile(x) for x in d.get("reds", [])], "source": "hand"}
    riv = d.get("rivers") or [[], [], [], []]
    c["rivers"] = [[[_tile(x), x.endswith("*")] for x in r] for r in riv]
    c["melds_others"] = [[_tile(x) for x in m] for m in (d.get("melds_others") or [[], [], [], []])]
    vis = [0] * 34
    for r in c["rivers"]:
        for t, _ in r:
            vis[t] += 1
    for m in c["melds_others"]:
        for t in m:
            vis[t] += 1
    if c["type"] in ("R1a", "R2"):
        c["discarded"] = _tile(d["discarded"])
        c["wait"] = chiitoi_wait(c["hand"])
        if c["wait"] is None:
            raise ValueError(f"{c['g']}: 七対子の聴牌（6対子＋1枚）になっていません")
        c["wait_left"] = d.get("wait_left", 4 - c["hand"][c["wait"]] - vis[c["wait"]])
        if c["type"] == "R2":
            if place_of(c["scores"], c["seat"]) != 4 or c["seat"] == c["oya"]:
                raise ValueError(f"{c['g']}: R2 は子でラス目の場面です（点数か席を見直してください）")
            same, up, han = r2_check(c["scores"], c["seat"], c["oya"], c["hand"], c["wait"], c["dora"],
                                     len(c["reds"]), c["honba"], c["kyotaku"])
            c["r2_check"] = {"dama_same_place": same, "riichi_can_rise": up, "han_dama": han}
    if c["type"] == "E3":
        c["called_tile"], c["from"] = _tile(d["called_tile"]), d["from"]
    want = 13 if c["type"] in ("R1a", "R2", "E3") else 14
    if sum(c["hand"]) != want:
        raise ValueError(f"{c['g']}: 手牌が {sum(c['hand'])} 枚です（{c['type']} は {want} 枚）")
    c["id"] = f"{c['type']}:hand:{c['g']}"
    return c


def custom(args):
    from research.chiitoitsu.render import Canvas, draw_position
    specs = [json.loads(line) for line in args.spec.read_text(encoding="utf-8").splitlines() if line.strip()]
    chosen = [from_spec(d) for d in specs]
    args.out.mkdir(parents=True, exist_ok=True)
    key = []
    for pi in range(0, len(chosen), 8):
        cv = Canvas(args.tiles)
        cv.text(f"七対子の場面集 v1・手で作った問（{pi // 8 + 1}/{(len(chosen) + 7) // 8}）", 30, (110, 70, 200))
        for i, c in enumerate(chosen[pi:pi + 8], pi + 1):
            q = question(c, f"H{i}")
            draw_position(cv, q)
            key.append({"no": f"H{i}", "id": c["id"], "type": c["type"], "kind": c["kind"], "choices": q["choices"],
                        "r2_check": c.get("r2_check")})
            if c.get("r2_check"):
                ok = c["r2_check"]["dama_same_place"] == (c["kind"] == "main") and c["r2_check"]["riichi_can_rise"]
                print(f"H{i} {c['id']}: 黙聴で着順が変わらない={c['r2_check']['dama_same_place']}、"
                      f"立直で上がりうる={c['r2_check']['riichi_can_rise']}（{c['kind']} として"
                      f"{'合っています' if ok else '合っていません。点差を見直してください'}）")
        cv.save(args.out / f"bench-v1-hand-{pi // 8 + 1}.png")
    (args.out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    qp = args.out / "questions.jsonl"
    qp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chosen), encoding="utf-8")
    with open(args.out / "answers.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["問", "第1候補（記号1つ）", "打ってよい手（記号をいくつでも。例: A,C）",
                    "迷い（1 迷わない / 2 少し / 3 かなり）", "ほかの可能性（任意）"])
        for k in key:
            w.writerow([k["no"], "", "", "", ""])
    sha = hashlib.sha256(qp.read_bytes()).hexdigest()
    (args.out / "SHA256.txt").write_text(f"questions.jsonl {sha}\n", encoding="utf-8")
    print(f"{len(chosen)} 問を {args.out} に書きました。questions.jsonl の SHA-256: {sha}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--games-dir", type=Path, required=True)
    m.add_argument("--since", default="2026-12-21")
    m.add_argument("--exclude", type=Path, help="測りの場面（sample.jsonl.gz）。同じ半荘は使わない")
    m.add_argument("--limit-games", type=int, default=0)
    m.add_argument("--workers", type=int, default=4)
    m.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--candidates", type=Path, required=True)
    s.add_argument("--tiles", type=Path, help="牌の絵の置き場（省略すると research/chiitoitsu/tiles）")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, required=True)
    h = sub.add_parser("custom")
    h.add_argument("--spec", type=Path, required=True)
    h.add_argument("--tiles", type=Path, help="牌の絵の置き場（省略すると research/chiitoitsu/tiles）")
    h.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    {"mine": mine, "sheet": sheet, "custom": custom}[args.cmd](args)


if __name__ == "__main__":
    main()
