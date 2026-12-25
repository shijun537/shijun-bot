"""shijun-oshijong-ai（RiichiLab のボット。旧名 shijun-bot）: pxr-mahjong の判断で RiichiLab を打つ。

使い方:
  python3 bot.py                      検証対局を1回打つ
  python3 bot.py --ranked             ランク戦を1試合打つ
  python3 bot.py --ranked --games 0   ランク戦を止めるまで打ち続ける
  python3 bot.py --no-model           pxr を使わず、前と同じツモ切りだけで打つ
  python3 bot.py --model it_01000.pt  自前で学習したモデル（牌譜・自己対戦）で打つ（pxr は使わない）

判断の流れ:
  - request_action に付いてくる observation を pxr-mahjong に渡し、手を選ばせる。
  - pxr の手と同じものを、サーバーが送ってきた possible_actions の中から探して返す。
  - pxr がエラーを出した・時間内に答えない・候補に無い手を返した、のどれかなら、
    前のボットと同じツモ切り（鳴き・ロンは見送り）で返す。
    どの場合も返事は possible_actions の中からなので、反則（チョンボ）にはならない。
  - --model を付けたときは、pxr の代わりに自前のモデル（model_agent.py）が手を選ぶ。
    流れ（候補の中から返す・間に合わなければツモ切り）は同じ。

トークンはコードに書かず、環境変数 RIICHILAB_TOKEN から読みます。
学習済みの重みは pxr-mahjong（Shintaro Minami 氏）のもので、CC BY-NC 4.0 です（README 参照）。
"""

import argparse
import asyncio
import concurrent.futures
import json
import logging
import os
import sys
import time

import websockets

# 接続先
VALIDATE_URL = "wss://game.riichi.dev/ws/validate"  # 検証対局（pending のボット用）
RANKED_URL = "wss://game.riichi.dev/ws/ranked"      # ランク戦（有効になったボット用）

# end_game のあと、validation_result が届くまで待つ最大秒数
RESULT_WAIT_SEC = 30

# pxr の答えを待つ最大秒数。RiichiLab は1手3秒の猶予なので、余裕を持たせる
DEFAULT_THINK_LIMIT = 2.0

log = logging.getLogger("shijun-bot")


# ---------------------------------------------------------------------------
# 予備の判断（前のボットと同じツモ切り）
# ---------------------------------------------------------------------------

def tsumogiri_action(possible_actions, seat, last_draw):
    """possible_actions から返す行動を1つ選ぶ（ツモ切り・見送り）。"""
    dahai = [a for a in possible_actions if a.get("type") == "dahai"]
    if dahai:
        # 1) サーバーがツモ切りの選択肢を明示していればそれを選ぶ
        for a in dahai:
            if a.get("tsumogiri") is True:
                return dict(a)
        # 2) 直前にツモった牌と同じ牌を切る（実質ツモ切り）
        if last_draw is not None:
            for a in dahai:
                if a.get("pai") == last_draw:
                    return dict(a)
        # 3) 鳴いた後などツモ牌がないときは、最初の打牌候補
        return dict(dahai[0])

    # 打牌がない = 鳴き・ロン・流局などの選択。見送れるなら見送る
    for a in possible_actions:
        if a.get("type") == "none":
            return dict(a)

    # 見送りもない珍しいケース。候補の先頭をそのまま返す（候補内なので反則にならない）
    if possible_actions:
        return dict(possible_actions[0])
    return {"type": "none"}


def finish_response(resp, msg, seat):
    """返事に actor と request_id を付ける。"""
    resp = dict(resp)
    # 打牌などには actor（自分の席）が必要。選択肢に無ければ足す
    if resp.get("type") != "none" and "actor" not in resp:
        resp["actor"] = seat
    # request_id は必ずそのまま返す（違う番号は反則扱い）
    if "request_id" in msg:
        resp["request_id"] = msg["request_id"]
    return resp


def fallback_response(msg, seat, last_draw):
    possible = msg.get("possible_actions") or []
    try:
        resp = tsumogiri_action(possible, seat, last_draw)
    except Exception:  # 念のため。判断で失敗しても候補の先頭で返す
        log.exception("予備の判断に失敗したので候補の先頭を返します")
        resp = dict(possible[0]) if possible else {"type": "none"}
    return finish_response(resp, msg, seat)


# ---------------------------------------------------------------------------
# pxr-mahjong の判断
# ---------------------------------------------------------------------------

class Brain:
    """pxr を1本のスレッドで動かし、時間内に答えなければツモ切りに切り替える。"""

    def __init__(self, agent, think_limit):
        self.agent = agent              # pxr_agent.PxrAgent か model_agent.ModelAgent（--no-model なら None）
        self.label = getattr(agent, "label", "pxr")   # ログに出す判断の名前
        self.think_limit = think_limit
        # pxr の呼び出しは必ずこのスレッドで、順番に行う
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pxr")
        self.busy = None                # 実行中の判断（終わっていなければ Future）
        self._reset_stats()

    def _reset_stats(self):
        self.stats = {"pxr": 0, "fallback": 0, "slowest": 0.0, "no_obs": 0}

    def new_game(self):
        self._reset_stats()
        if self.agent:
            self.pool.submit(self.agent.new_game)

    def end_game(self):
        if self.agent:
            self.pool.submit(self.agent.end_game)
        log.info("この対局の判断: %s %d 回、ツモ切りに切り替え %d 回（うち observation なし %d 回）、"
                 "いちばん遅かった手 %.2f 秒",
                 self.label, self.stats["pxr"], self.stats["fallback"], self.stats["no_obs"],
                 self.stats["slowest"])
        total = self.stats["pxr"] + self.stats["fallback"]
        # 止める線の目安: 候補の中から選ぶ作りなので、切り替えが 1% を超えるなら observation の読み違いを疑う
        if self.agent and total and self.stats["fallback"] / total > 0.01:
            log.warning("ツモ切りへの切り替えが %.1f%% あります（目安は 1%% 未満）。bot.log を確かめてください",
                        100 * self.stats["fallback"] / total)

    @property
    def fatal(self):
        """この実行ではもう判断を使えない理由（無ければ None）。"""
        return getattr(self.agent, "fatal", None)

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)

    async def respond(self, msg, seat, last_draw):
        """request_action への返事を作る。どんな場合も possible_actions の中から返す。"""
        from pxr_agent import PxrResting, match_possible

        started = time.monotonic()
        possible = msg.get("possible_actions") or []
        b64 = msg.get("observation")

        if self.agent is None:
            return self._fallback(msg, seat, last_draw)
        if not b64:
            log.warning("observation が無いのでツモ切りで返します")
            self.stats["no_obs"] += 1
            return self._fallback(msg, seat, last_draw)

        if self.busy is not None and not self.busy.done():
            # 前の判断がまだ終わっていない（pxr が止まっている）。待たずにツモ切りで返す。
            # pxr にはこの手のイベントを後で記録から渡し直す。
            log.warning("前の判断がまだ終わっていないので、ツモ切りで返します")
            try:
                self.agent.skip(b64)
            except Exception:
                log.debug("observation を読めませんでした", exc_info=True)
            return self._fallback(msg, seat, last_draw)

        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(self.pool, self.agent.decide, b64)
        self.busy = fut
        try:
            move = await asyncio.wait_for(asyncio.shield(fut), timeout=self.think_limit)
        except asyncio.TimeoutError:
            log.warning("%s が %.1f 秒以内に答えなかったので、ツモ切りで返します", self.label, self.think_limit)
            return self._fallback(msg, seat, last_draw)
        except PxrResting:  # この対局では pxr を休ませている（理由は一度だけ記録済み）
            return self._fallback(msg, seat, last_draw)
        except Exception:
            log.exception("%s の判断でエラーが出たので、ツモ切りで返します", self.label)
            return self._fallback(msg, seat, last_draw)

        elapsed = time.monotonic() - started
        self.stats["slowest"] = max(self.stats["slowest"], elapsed)

        if possible:
            chosen = match_possible(move, possible)
            if chosen is None:
                log.warning("%s の手 %s が候補に無いので、ツモ切りで返します", self.label, move)
                return self._fallback(msg, seat, last_draw)
        else:
            # 候補が付いていないときは、pxr の手（observation 上の合法手）をそのまま返す
            chosen = move
        self.stats["pxr"] += 1
        log.debug("%s: %s（%.3f 秒）", self.label, chosen, elapsed)
        return finish_response(chosen, msg, seat)

    def _fallback(self, msg, seat, last_draw):
        self.stats["fallback"] += 1
        return fallback_response(msg, seat, last_draw)


# ---------------------------------------------------------------------------
# 通信
# ---------------------------------------------------------------------------

async def play_one_game(url, token, wait_result, brain):
    """1回つないで1局（1試合）打つ。

    wait_result: True なら end_game のあと validation_result を待つ（検証用）。
    戻り値: 検証の合否（True/False）。ランク戦や結果不明なら None。
    """
    headers = {"Authorization": f"Bearer {token}"}
    seat = 0
    last_draw = None
    game_over = False
    result = None

    # observation は大きくなることがあるので、受け取れる大きさの上限を外す
    async with websockets.connect(url, additional_headers=headers, max_size=None) as ws:
        while True:
            try:
                timeout = RESULT_WAIT_SEC if game_over else None
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
            except asyncio.TimeoutError:
                log.info("結果の通知が来なかったので終了します")
                break
            except websockets.ConnectionClosed as e:
                log.info("サーバーが接続を閉じました: %s", e)
                break

            if isinstance(raw, bytes):  # バイナリは無視する決まり
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                log.warning("JSONとして読めないメッセージを無視: %r", raw[:200])
                continue
            if not isinstance(msg, dict):
                continue

            kind = msg.get("type")

            # トークン違いなどのとき、サーバーは {"error": "..."} を送って切ります
            if kind is None and "error" in msg:
                log.error("サーバーからのエラー: %s", msg["error"])
                continue

            if kind == "start_game":
                seat = msg.get("id", 0)
                brain.new_game()
                log.info("対局開始。自分の席: %s", seat)
            elif kind == "start_kyoku":
                last_draw = None
                log.info("局開始: %s%s局 %s本場",
                         msg.get("bakaze"), msg.get("kyoku"), msg.get("honba"))
            elif kind == "tsumo":
                if msg.get("actor") == seat and msg.get("pai") not in (None, "?"):
                    last_draw = msg["pai"]
            elif kind in ("dahai", "chi", "pon", "daiminkan", "ankan", "kakan"):
                if msg.get("actor") == seat:
                    last_draw = None
            elif kind == "request_action":
                try:
                    resp = await brain.respond(msg, seat, last_draw)
                except Exception:  # 最後の砦。何があってもツモ切りで返す
                    log.exception("判断で想定外のエラー。ツモ切りで返します")
                    resp = fallback_response(msg, seat, last_draw)
                await ws.send(json.dumps(resp))
                log.debug("返信: %s", resp)
            elif kind == "action_ack":
                status = msg.get("status")
                if status in ("rejected", "unparseable"):
                    log.error("返信が反則扱いになりました: %s", msg)
                elif status == "defaulted":
                    log.warning("時間切れで自動処理されました: %s", msg)
            elif kind in ("hora", "ryukyoku", "end_kyoku"):
                log.info("局の結果: %s", msg)
            elif kind == "end_game":
                log.info("対局終了。最終点数: %s", msg.get("scores"))
                brain.end_game()
                if not wait_result:
                    break  # ランク戦は1接続1試合。終わったら切る
                game_over = True  # 検証では、このあと validation_result が届く
            elif kind == "validation_result":
                result = bool(msg.get("passed"))
                if result:
                    log.info("検証に合格しました！ %s", msg)
                else:
                    log.error("検証に不合格: %s", msg)
                break
            elif kind == "error":
                log.error("サーバーからのエラー: %s", msg)
            # それ以外の知らないイベントは無視する
    return result


async def play(url, token, ranked, games, brain):
    """検証なら1回、ランク戦なら games 回（0 なら止めるまで）打つ。"""
    played = 0
    while True:
        try:
            result = await play_one_game(url, token, not ranked, brain)
        except websockets.InvalidStatus as e:
            # 接続そのものを断られた（トークン違い、検証中の重複など）
            body = e.response.body.decode("utf-8", "replace") if e.response.body else ""
            log.error("接続を断られました（HTTP %s）: %s",
                      e.response.status_code, body or "理由の記載なし")
            return False
        except OSError as e:
            log.error("サーバーにつながりませんでした: %s", e)
            return False

        if not ranked:
            if result is None:
                log.error("検証の結果を受け取れませんでした。ログを確認してください。")
            return bool(result)

        played += 1
        log.info("ランク戦 %d 試合目が終わりました", played)
        if brain.fatal:
            log.error("判断を使えなくなったので、ここで止めます: %s", brain.fatal)
            return False
        if games and played >= games:
            return True
        await asyncio.sleep(3)  # 少し待ってから次の試合の待ち行列に入る


def load_agent(args):
    """pxr-mahjong を読み込む。失敗したら None（呼ぶ側で止める）。"""
    try:
        from pxr_agent import PxrAgent
        started = time.monotonic()
        agent = PxrAgent(weights=args.weights, device=args.device, threads=args.threads)
    except ImportError as e:
        log.error("pxr-mahjong が入っていません（%s）。README の手順でインストールしてください。", e)
        return None
    except Exception:
        log.exception("pxr-mahjong の重みを読み込めませんでした")
        return None
    log.info("pxr-mahjong を読み込みました（%.1f 秒）: %s",
             time.monotonic() - started, agent.describe())
    return agent


def load_model_agent(args):
    """自前のモデルを読み込み、起動時の確かめ（形・読み戻し・1手の時間）をする。失敗したら None。"""
    try:
        from model_agent import ModelAgent
        started = time.monotonic()
        agent = ModelAgent(args.model, device=args.device, threads=args.threads)
        check = agent.self_check()
    except ImportError as e:
        log.error("モデルを動かす道具が入っていません（%s）。docs/MODEL_BOT.md の手順で入れてください。", e)
        return None
    except Exception:
        log.exception("自前のモデルを読み込めませんでした")
        return None
    log.info("自前のモデルを読み込みました（%.1f 秒）: %s", time.monotonic() - started, agent.describe())
    log.info("起動時の確かめ: %d 手、1手の中央値 %.4f 秒、最遅 %.4f 秒",
             check["decisions"], check["median_sec"] or 0.0, check["max_sec"] or 0.0)
    if check["max_sec"] and check["max_sec"] > args.think_limit / 2:
        log.warning("最遅の手が持ち時間の目安（%.1f 秒）の半分を超えています。--threads を見直してください",
                    args.think_limit)
    return agent


def main():
    parser = argparse.ArgumentParser(description="shijun-oshijong-ai（pxr-mahjong で打つ RiichiLab 用ボット）")
    parser.add_argument("--ranked", action="store_true",
                        help="ランク戦に出る（指定しなければ検証対局）")
    parser.add_argument("--games", type=int, default=1,
                        help="ランク戦で打つ試合数。0 なら Ctrl+C で止めるまで続ける（初期値 1）")
    parser.add_argument("--url", help="接続先を直接指定する（テスト用）")
    parser.add_argument("--no-model", action="store_true",
                        help="pxr を使わず、ツモ切りだけで打つ（前のボットと同じ）")
    parser.add_argument("--device", default="cpu",
                        help="pxr を動かす場所: cpu（初期値）、cuda（NVIDIA の GPU）、mps（Mac）")
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU で使うスレッド数（初期値は pxr が自動で決める）")
    parser.add_argument("--model", default=None,
                        help="自前で学習したモデルの .pt（training.model の形式）。付けると pxr の代わりにこれで打つ")
    parser.add_argument("--weights", default=None,
                        help="使う重みの名前か .pt ファイルの場所（初期値は pxr の公開版）")
    parser.add_argument("--think-limit", type=float, default=DEFAULT_THINK_LIMIT,
                        help=f"pxr の答えを待つ最大秒数。超えたらツモ切りで返す（初期値 {DEFAULT_THINK_LIMIT}）")
    args = parser.parse_args()

    # 画面と bot.log の両方にログを書く（トークンはどこにも書き出さない）
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler("bot.log", encoding="utf-8")],
    )

    token = os.environ.get("RIICHILAB_TOKEN", "").strip()
    if not token:
        print("環境変数 RIICHILAB_TOKEN にボットのトークンを設定してください。", file=sys.stderr)
        sys.exit(1)

    if args.model and (args.no_model or args.weights):
        print("--model は --no-model・--weights と一緒には使えません。", file=sys.stderr)
        sys.exit(2)

    agent = None
    if args.model:
        agent = load_model_agent(args)
        if agent is None:
            print("自前のモデルを使えないので止めます。bot.log を確かめてください。", file=sys.stderr)
            sys.exit(1)
    elif not args.no_model:
        agent = load_agent(args)
        if agent is None:
            print("pxr-mahjong を使えないので止めます。ツモ切りだけで打つときは --no-model を付けてください。",
                  file=sys.stderr)
            sys.exit(1)

    brain = Brain(agent, args.think_limit)
    url = args.url or (RANKED_URL if args.ranked else VALIDATE_URL)
    log.info("接続します: %s", url)
    try:
        ok = asyncio.run(play(url, token, args.ranked, args.games, brain))
    except KeyboardInterrupt:
        log.info("止めました")
        ok = True
    finally:
        brain.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
