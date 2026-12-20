"""手元で bot.py を試すための模擬 RiichiLab サーバー（本物とは細部が違います）。

riichienv で天鳳ルールの東南戦（4人・赤あり）を回し、1つの席を WebSocket の先の bot.py に、
残り3席を riichienv のランダムなボットに打たせます。
bot.py の返事が possible_actions の中にあるか、合法手かを毎回確かめ、最後に集計を出します。

  python tests/mock_server.py --games 2 --port 8765 &
  RIICHILAB_TOKEN=dummy python bot.py --ranked --games 2 --url ws://127.0.0.1:8765

わざと壊れた observation を混ぜるとき: --bad-obs-every 7
"""
import argparse
import asyncio
import base64
import json
import random
import sys
import time

import websockets
from riichienv import GameRule, RiichiEnv
from riichienv.agents import RandomAgent

STATS = {"requests": 0, "illegal": 0, "not_in_possible": 0, "games": 0, "ranks": [], "slowest": 0.0,
         "types": {}}


def possible_from(obs):
    out = []
    for a in obs.legal_actions():
        m = a.to_mjai()
        m = dict(json.loads(m) if isinstance(m, str) else m)
        m.setdefault("actor", obs.player_id)
        if m["type"] == "dahai":
            m["tsumogiri"] = obs.drawn_tile is not None and a.tile == obs.drawn_tile
        out.append(m)
    return out


async def run_game(ws, args, game_no):
    seat = random.Random(args.seed + game_no).randrange(4) if args.random_seat else 0
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), seed=args.seed + game_no)
    others = RandomAgent()
    obs = env.reset()
    await ws.send(json.dumps({"type": "start_game", "id": seat}))
    req = 0
    while not env.done():
        acts = {}
        for s, o in obs.items():
            if s != seat:
                acts[s] = others.act(o)
                continue
            for line in o.new_events():
                ev = json.loads(line)
                if ev.get("type") != "start_game":
                    await ws.send(json.dumps(ev))
            req += 1
            possible = possible_from(o)
            b64 = o.serialize_to_base64()
            if args.bad_obs_every and req % args.bad_obs_every == 0:
                b64 = base64.b64encode(b"broken").decode()
            msg = {"type": "request_action", "request_id": req, "possible_actions": possible, "observation": b64}
            t = time.monotonic()
            await ws.send(json.dumps(msg))
            reply = json.loads(await ws.recv())
            dt = time.monotonic() - t
            STATS["requests"] += 1
            STATS["slowest"] = max(STATS["slowest"], dt)
            if reply.pop("request_id", None) != req:
                print("request_id が違う:", reply, file=sys.stderr)
                STATS["illegal"] += 1
            if reply not in possible:
                STATS["not_in_possible"] += 1
                print("候補に無い返事:", reply, possible, file=sys.stderr)
            legal = {la.to_mjai(): la for la in o.legal_actions()}
            picked = o.select_action_from_mjai(json.dumps(reply))
            act = legal.get(picked.to_mjai()) if picked is not None else None
            if act is None:
                STATS["illegal"] += 1
                print("合法手でない返事:", reply, file=sys.stderr)
                act = o.legal_actions()[0]
            STATS["types"][reply["type"]] = STATS["types"].get(reply["type"], 0) + 1
            await ws.send(json.dumps({"type": "action_ack", "request_id": req, "status": "accepted"}))
            acts[s] = act
        obs = env.step(acts)
    ranks = env.ranks()
    STATS["ranks"].append(ranks[seat])
    STATS["games"] += 1
    await ws.send(json.dumps({"type": "end_game", "scores": list(env.scores())}))
    print(f"試合 {game_no + 1}: 席 {seat}、順位 {ranks[seat]}、点数 {list(env.scores())}", file=sys.stderr)


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--random-seat", action="store_true")
    p.add_argument("--bad-obs-every", type=int, default=0)
    args = p.parse_args()
    done = asyncio.Event()
    count = {"n": 0}

    async def handler(ws):
        await run_game(ws, args, count["n"])
        count["n"] += 1
        await ws.close()
        if count["n"] >= args.games:
            done.set()

    async with websockets.serve(handler, "127.0.0.1", args.port, max_size=None):
        await done.wait()
    print("集計:", json.dumps(STATS, ensure_ascii=False), file=sys.stderr)
    sys.exit(1 if STATS["illegal"] or STATS["not_in_possible"] else 0)


if __name__ == "__main__":
    asyncio.run(main())
