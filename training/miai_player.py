"""Miai 麻雀（mikiri エンジン）を、RiichiEnv の卓に座らせるプレイヤー。

Miai は MJAI のイベントを1席の見え方で受け取り、MJAI の手を返します。このプレイヤーは
riichienv の Observation から、その席の新しいイベント（obs.new_events()）を取り出して流し、
返ってきた手を合法手の中から探して返します。見つからないときは数えたうえで、
見送りが合法なら見送り、そうでなければ最初の合法手にします（反則にはしません）。

使い方（training.duplicate・training.evaluate のプレイヤー指定）:
  miai:B                    ボット B（mikiri.json のボット ID）。重みは環境変数 MIKIRI_MODEL
  miai:J@<重みのパス>       ボット J を、別の重みのファイルで（例 riichi-4p-H-2612.safetensors）

環境変数:
  MIKIRI_LIB       ビルドした mikiri_c の .dll / .so（mikiri.json は、このファイルと同じフォルダのものが読まれます）
  MIKIRI_MODEL     重み（riichi-4p-2612.safetensors など）。指定に @ が無いときに使います
  MIKIRI_BINDINGS  mikiri の bindings/python のフォルダ（mikiri を pip で入れていなければ）

mikiri のコードは MIT、Miai の重みは Miai Model License 1.0 です（NOTICE.md）。
重みはこのリポジトリに入れません。Miai の手を手本にして学ぶと蒸留にあたるので、学習には使わず、
卓の相手と打ち比べだけに使います（docs/HOLOJAN_TRAINING.md）。
"""

import json
import os
import sys
from pathlib import Path

_LIBS = {}     # MIKIRI_LIB のパス -> MikiriLibrary（同じ .dll は1回だけ読む）
_MODELS = {}   # 重みのパス -> モデル（打ち比べの A と B で同じ重みを共有する）


def _load_model(path, lib_path=None, bindings=None):
    lib_path = lib_path or os.environ.get("MIKIRI_LIB")
    bindings = bindings or os.environ.get("MIKIRI_BINDINGS")
    if not lib_path:
        raise RuntimeError("MIKIRI_LIB（ビルドした mikiri_c の .dll / .so）を指定してください")
    if bindings and bindings not in sys.path:
        sys.path.insert(0, bindings)
    from mikiri import MikiriLibrary
    lib = _LIBS.get(lib_path)
    if lib is None:
        lib = _LIBS[lib_path] = MikiriLibrary(lib_path)
    key = (lib_path, str(path))
    if key not in _MODELS:
        _MODELS[key] = lib.load_file(path)
    return _MODELS[key]


def parse_spec(spec):
    """'miai:B' -> ('B', None)、'miai:J@C:\\w\\h.safetensors' -> ('J', 'C:\\w\\h.safetensors')。"""
    body = spec[len("miai:"):] if spec.startswith("miai:") else spec
    bot, _, path = body.partition("@")
    if not bot:
        raise ValueError(f"Miai のボット ID がありません: {spec!r}（例 miai:B）")
    return bot, (path or None)


def _as_dict(x):
    return json.loads(x) if isinstance(x, str) else dict(x)


def _key(a):
    """手が同じかどうかを比べる鍵（tsumogiri と actor は比べない）。"""
    consumed = a.get("consumed")
    return (a.get("type"), a.get("pai"), tuple(sorted(consumed)) if isinstance(consumed, list) else None, a.get("target"))


def find_legal(obs, reply):
    """MJAI の手 reply を obs の合法手から探す。無ければ None。"""
    sel = getattr(obs, "select_action_from_mjai", None)
    if sel is not None:
        try:
            a = sel(reply)
            if a is not None:
                return a
        except Exception:
            pass
    want = _key(reply)
    for a in obs.legal_actions():
        try:
            if _key(_as_dict(a.to_mjai())) == want:
                return a
        except Exception:
            continue
    return None


def pass_action(obs):
    """見送り（MJAI の none）が合法ならその手を返す。"""
    for a in obs.legal_actions():
        try:
            if _as_dict(a.to_mjai()).get("type") == "none":
                return a
        except Exception:
            continue
    return None


class MiaiPlayer:
    """Miai の1ボット。対局ごと・席ごとに mikiri のセッションを1つ持つ。

    training.evaluate / training.duplicate の形（new_game()・act(obs)）と、
    selfplay の形（new_game(対局番号)・act_batch([(対局番号, 席, obs), ...])）の両方で使えます。
    """

    def __init__(self, bot="B", model_path=None, model=None, name=None):
        self.bot = bot
        self.model = model if model is not None else _load_model(model_path or os.environ.get("MIKIRI_MODEL")
                                                                 or _missing_model())
        self.name = name or f"miai:{bot}"
        self.sessions = {}   # (対局番号, 席) -> [セッション, これまでに流したイベント]
        self.fallbacks = 0   # Miai の手が合法手に見つからず、見送りか最初の合法手にした回数（0 のはず）
        self.errors = 0      # mikiri がエラーを出した回数（セッションを作り直して続けます）

    def new_game(self, gid=None):
        for k in [k for k in self.sessions if k[0] == gid]:
            self._close(k)

    def _close(self, k):
        sess, _ = self.sessions.pop(k)
        try:
            sess.close()
        except Exception:
            pass

    def _feed(self, k, seat, events):
        entry = self.sessions.get(k)
        if entry is None:
            entry = self.sessions[k] = [self.model.new_mjai_session(seat=seat, bot=self.bot), []]
            if not any(e.get("type") == "start_game" for e in events):
                events = [{"type": "start_game"}] + events
        entry[1].extend(events)
        try:
            return entry[0].feed(events)
        except Exception:
            # セッションの状態が崩れたので、この対局のイベントを最初から流し直して1回だけやり直す
            self.errors += 1
            history = entry[1]
            self._close(k)
            sess = self.model.new_mjai_session(seat=seat, bot=self.bot)
            self.sessions[k] = [sess, history]
            try:
                return sess.feed(history)
            except Exception:
                self.errors += 1
                return {}

    def decide(self, gid, obs):
        seat = obs.player_id
        events = [_as_dict(e) for e in obs.new_events()]
        res = self._feed((gid, seat), seat, events)
        reply = res.get("reply") if res else None
        if reply and reply.get("type") != "none":
            a = find_legal(obs, reply)
            if a is not None:
                return a
            self.fallbacks += 1
        p = pass_action(obs)
        if p is not None:
            return p
        if not reply or reply.get("type") == "none":
            self.fallbacks += 1
        return obs.legal_actions()[0]

    def act(self, obs):
        return self.decide(None, obs)

    def act_batch(self, items):
        return [self.decide(gid, obs) for gid, _, obs in items]

    def close(self):
        for k in list(self.sessions):
            self._close(k)


def _missing_model():
    raise RuntimeError("Miai の重みを MIKIRI_MODEL か、指定の @ のあとに書いてください（例 miai:B@riichi-4p-2612.safetensors）")


def make_miai_player(spec):
    bot, path = parse_spec(spec)
    return MiaiPlayer(bot, model_path=path)
