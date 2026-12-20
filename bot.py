"""shijun-bot: RiichiLab の検証対局に通り、ランク戦にも出られる最小ボット。

使い方:
  python3 bot.py                  検証対局を1回打つ
  python3 bot.py --ranked         ランク戦を1試合打つ
  python3 bot.py --ranked --games 0   ランク戦を止めるまで打ち続ける

方針はとてもシンプルです。
  - 打牌の番: 引いた牌をそのまま切る（ツモ切り）。
  - 鳴き・ロンなどの選択肢が来たとき: すべて見送る（none）。
  - 返事は必ずサーバーが送ってきた possible_actions の中から選ぶ。

トークンはコードに書かず、環境変数 RIICHILAB_TOKEN から読みます。
"""

import argparse
import asyncio
import json
import logging
import os
import sys

import websockets

# 接続先
VALIDATE_URL = "wss://game.riichi.dev/ws/validate"  # 検証対局（pending のボット用）
RANKED_URL = "wss://game.riichi.dev/ws/ranked"      # ランク戦（有効になったボット用）

# end_game のあと、validation_result が届くまで待つ最大秒数
RESULT_WAIT_SEC = 30

log = logging.getLogger("shijun-bot")


def choose_action(possible_actions, seat, last_draw):
    """possible_actions から返す行動を1つ選ぶ（選択肢の中身はそのまま使う）。

    seat:      自分の席番号（start_game の id）
    last_draw: 自分が直前にツモった牌（わからなければ None）
    """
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


def build_response(msg, seat, last_draw):
    """request_action に対する返信（dict）を作る。"""
    possible = msg.get("possible_actions") or []
    try:
        resp = choose_action(possible, seat, last_draw)
    except Exception:  # 念のため。判断で失敗しても候補の先頭で返す
        log.exception("行動の選択に失敗したので候補の先頭を返します")
        resp = dict(possible[0]) if possible else {"type": "none"}

    # 打牌などには actor（自分の席）が必要。選択肢に無ければ足す
    if resp.get("type") != "none" and "actor" not in resp:
        resp["actor"] = seat
    # request_id は必ずそのまま返す（違う番号は反則扱い）
    if "request_id" in msg:
        resp["request_id"] = msg["request_id"]
    return resp


async def play_one_game(url, token, wait_result):
    """1回つないで1局（1試合）打つ。

    wait_result: True なら end_game のあと validation_result を待つ（検証用）。
    戻り値: 検証の合否（True/False）。ランク戦や結果不明なら None。
    """
    headers = {"Authorization": f"Bearer {token}"}
    seat = 0
    last_draw = None
    game_over = False
    result = None

    async with websockets.connect(url, additional_headers=headers) as ws:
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
                resp = build_response(msg, seat, last_draw)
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


async def play(url, token, ranked, games):
    """検証なら1回、ランク戦なら games 回（0 なら止めるまで）打つ。"""
    played = 0
    while True:
        try:
            result = await play_one_game(url, token, wait_result=not ranked)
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
        if games and played >= games:
            return True
        await asyncio.sleep(3)  # 少し待ってから次の試合の待ち行列に入る


def main():
    parser = argparse.ArgumentParser(description="shijun-bot（RiichiLab 用の最小ボット）")
    parser.add_argument("--ranked", action="store_true",
                        help="ランク戦に出る（指定しなければ検証対局）")
    parser.add_argument("--games", type=int, default=1,
                        help="ランク戦で打つ試合数。0 なら Ctrl+C で止めるまで続ける（初期値 1）")
    parser.add_argument("--url", help="接続先を直接指定する（テスト用）")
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

    url = args.url or (RANKED_URL if args.ranked else VALIDATE_URL)
    log.info("接続します: %s", url)
    try:
        ok = asyncio.run(play(url, token, args.ranked, args.games))
    except KeyboardInterrupt:
        log.info("止めました")
        ok = True
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
