"""自己対戦で使う卓（RiichiEnv）の作り方と、何局かをまとめて同時に進める仕組み。

ルールは設定の "ruleset" で選びます。学習と評価は必ず同じルールで打ちます。
  tenhou   天鳳ルール（RiichiLab のランク戦と同じ。初期値）
  holojan  ホロじゃんに近いルール（雀魂の設定から国士十三面をシングル役満に戻したもの）。
           切り上げ満貫は、tools/build_riichienv_kiriage.py で作った riichienv を入れたときだけ有効です。
"""

import sys
from collections import defaultdict

GAME_MODE = "4p-red-half"   # 4人・東南戦・赤あり


def make_rule(ruleset):
    from riichienv import GameRule
    if ruleset == "tenhou":
        return GameRule.default_tenhou()
    if ruleset == "holojan":
        try:                                  # training/holojan.py があればそれを使う（同じ中身）
            from training.holojan import holojan_rule
            return holojan_rule()
        except ImportError:
            rule = GameRule.default_mjsoul()
            rule.is_kokushi_musou_13machi_double = False
            return rule
    raise ValueError(f"ruleset は tenhou か holojan です（{ruleset!r} が指定されました）")


def kiriage_enabled():
    """入っている riichienv が切り上げ満貫（30符4翻のロンが 8000 点）なら True。"""
    from riichienv import calculate_score
    return calculate_score(4, 30, False, False, 0, 4).pay_ron == 8000


def check_ruleset(ruleset, require_kiriage=False):
    """ルールの準備ができているかを確かめ、画面に出す説明を返す。"""
    make_rule(ruleset)
    if ruleset != "holojan":
        return "天鳳ルール（RiichiLab のランク戦と同じ）"
    kiri = kiriage_enabled()
    if require_kiriage and not kiri:
        sys.exit("切り上げ満貫の riichienv が入っていません。python tools/build_riichienv_kiriage.py で作って入れるか、"
                 "設定の require_kiriage を false にしてください。")
    return "ホロじゃんに近いルール（切り上げ満貫" + ("あり）" if kiri else "なし: 普通の riichienv のため）")


def make_env(seed, ruleset="tenhou"):
    from riichienv import RiichiEnv
    return RiichiEnv(game_mode=GAME_MODE, rule=make_rule(ruleset), seed=seed, skip_mjai_logging=True)


def is_legal(obs, action):
    """選んだ手が、その場面の合法手かどうか（行動番号が mask に入っているか）。"""
    try:
        idx = action.encode()
    except Exception:
        return False
    mask = obs.mask()
    return 0 <= idx < len(mask) and mask[idx] == 1


class IllegalActionError(RuntimeError):
    pass


def run_games(specs, parallel, ruleset="tenhou", on_points=None, on_end=None, check_legal=True,
              max_steps=20000):
    """specs: [(seed, [席0〜3のプレイヤー])] の対局を、parallel 局ずつ同時に進める。

    プレイヤーは act_batch([(対局番号, 席, Observation), ...]) -> [Action, ...] を持つもの。
    同じプレイヤーが複数の卓・複数の席を受け持つときは、その判断をまとめて1回で渡します（GPU で速い）。
    on_points(対局番号, 席, 点の増減) は持ち点が動くたびに、on_end(対局番号, 順位, 最終持ち点) は終局時に呼びます。
    check_legal=True なら、選ばれた手がすべて合法手かを確かめ、違えば止めます。
    戻り値: 対局ごとの {"seed", "ranks", "scores", "steps"}。
    """
    results = [None] * len(specs)
    active = {}
    nxt = 0

    def start(gid):
        env = make_env(specs[gid][0], ruleset)
        obs = env.reset()
        for p in {id(p): p for p in specs[gid][1]}.values():
            if hasattr(p, "new_game"):
                p.new_game(gid)
        active[gid] = [env, obs, list(env.scores()), 0]

    while nxt < len(specs) and len(active) < parallel:
        start(nxt)
        nxt += 1

    while active:
        requests, owners = defaultdict(list), {}
        for gid, (env, obs, _, _) in active.items():
            # riichienv は観測を Rust の HashMap から dict にして返すので、席の並びがプロセスごとに変わる。
            # 並びが変わると、まとめて判断するときの行と乱数の対応が変わり、同じ種でも結果がずれる。席の番号順にそろえる。
            for seat, o in sorted(obs.items()):
                p = specs[gid][1][seat]
                requests[id(p)].append((gid, seat, o))
                owners[id(p)] = p
        chosen = defaultdict(dict)
        for pid, items in requests.items():
            acts = owners[pid].act_batch(items)
            for (gid, seat, o), a in zip(items, acts):
                if check_legal and not is_legal(o, a):
                    raise IllegalActionError(f"対局 {gid} の席 {seat} で合法手でない手 {a} が選ばれました")
                chosen[gid][seat] = a

        for gid in list(active):
            env, _, prev, steps = active[gid]
            obs = env.step(chosen.get(gid, {}))
            steps += 1
            pts = list(env.scores())
            if on_points:
                for s in range(4):
                    if pts[s] != prev[s]:
                        on_points(gid, s, pts[s] - prev[s])
            if env.done():
                ranks, scores = [int(r) for r in env.ranks()], [int(s) for s in env.scores()]
                results[gid] = {"seed": specs[gid][0], "ranks": ranks, "scores": scores, "steps": steps}
                if on_end:
                    on_end(gid, ranks, scores)
                del active[gid]
                if nxt < len(specs):
                    start(nxt)
                    nxt += 1
            elif steps > max_steps:
                raise RuntimeError(f"対局 {gid} が {max_steps} 手を過ぎても終わりません")
            else:
                active[gid] = [env, obs, pts, steps]
    return results
