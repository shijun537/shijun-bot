"""自前で学習したモデル（牌譜モデル・自己対戦のモデル）で RiichiLab を打つ部分。

bot.py の Brain から、pxr_agent.PxrAgent と同じ窓口（new_game / end_game / skip / decide）で呼びます。
判断は打ち比べ（selfplay.players.ModelPlayer、greedy=True）とまったく同じ作りです。
  - 合法手が1つしかない場面では、モデルを使わずにその手を返す
  - それ以外は合法手の mask を掛けたロジットの argmax
  - 行動番号が合法手に当たらなければ、数えたうえで最初の合法手

モデルの入力は、その場面の Observation だけで決まります（encode_extended と mask）。
pxr と違って対局の記録を持たないので、途中で失敗しても立て直しは要りません。

形の確かめ（holojan/loops.md の決まり）:
  - 起動時: 手元の riichienv で天鳳ルールの局面を作り、base64 にして読み戻し、
    入力の形がモデルと合うこと・読み戻しても入力が変わらないことを確かめる。合わなければ起動しない。
  - 対局中: 最初の observation で入力の形を書き出し、モデルと合わなければ、
    その実行ではもうモデルを使わない（fatal を立て、bot.py はその試合のあと止まる）。
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

log = logging.getLogger("shijun-bot.model")


class ModelShapeError(RuntimeError):
    """observation から作った入力の形が、モデルの期待と合わない。"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelAgent:
    """チェックポイント（training.model.save の形式）を読んで、1手ずつ判断する。"""

    label = "model"

    def __init__(self, path, device="cpu", threads=None):
        import torch
        import riichienv as rv

        from pxr_agent import PxrResting  # 休ませるときの例外は pxr と共通（Brain が扱う）
        from selfplay.players import ModelPlayer, PolicyAdapter

        self._rv = rv
        self._resting_exc = PxrResting
        if threads:
            torch.set_num_threads(int(threads))
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"重みのファイルがありません: {self.path}")
        self.sha256 = _sha256(self.path)

        # 自己対戦のチェックポイントには、使ったモデルの窓口（policy_module）が書いてある
        ck = torch.load(self.path, map_location="cpu", weights_only=False)
        meta = ck.get("selfplay") or {}
        self.policy_module = meta.get("policy_module") or "training.model"
        self.ruleset = meta.get("ruleset")
        self.iteration = meta.get("iteration")
        del ck
        self.adapter = PolicyAdapter(self.policy_module)
        model, ck = self.adapter.load(str(self.path), device)
        self.step = ck.get("step")
        self.config = dict(getattr(model, "config", {}) or {})
        self.player = ModelPlayer(f"model:{self.path.name}", model, self.adapter, device, greedy=True)
        self.in_shape = self._expected_input(model)
        self.n_actions = self._expected_actions(model)

        self._resting = False   # この対局ではモデルを使わない
        self.fatal = None       # この実行ではもうモデルを使わない理由（形が合わないなど）
        self._checked = False   # サーバーの observation で形を確かめたか
        self._game_fallbacks = 0

    # ---- 形 ----

    @staticmethod
    def _expected_input(model):
        stem = getattr(model, "stem", None)
        conv = stem[0] if stem is not None else None
        ch = getattr(conv, "in_channels", None)
        return ch

    @staticmethod
    def _expected_actions(model):
        head = getattr(model, "head", None)
        last = head[-1] if head is not None else None
        return getattr(last, "out_features", None)

    def _check_shape(self, obs, where):
        x, m = self.adapter.features(obs)
        shape = tuple(x.shape)
        log.info("入力の形（%s）: x=%s mask=%s。モデルの期待: チャンネル %s、行動 %s",
                 where, shape, tuple(m.shape), self.in_shape, self.n_actions)
        problems = []
        if self.in_shape is not None and shape[0] != self.in_shape:
            problems.append(f"入力のチャンネル数 {shape[0]} がモデルの {self.in_shape} と違う")
        if self.n_actions is not None and m.shape[0] != self.n_actions:
            problems.append(f"合法手の数 {m.shape[0]} がモデルの行動の数 {self.n_actions} と違う")
        if problems:
            raise ModelShapeError("、".join(problems))
        return x, m

    def self_check(self, decisions=60):
        """起動時の確かめ。天鳳ルールの局面で、読み戻し・形・1手の時間を確かめる。

        戻り値: {"decisions": 回数, "median_sec": 中央値, "max_sec": 最遅}
        合わなければ ModelShapeError（呼ぶ側で起動をやめる）。
        """
        import numpy as np
        from riichienv import GameRule, RiichiEnv
        from riichienv.agents import RandomAgent

        env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), seed=0)
        others = RandomAgent()
        obs = env.reset()
        times, first = [], True
        while not env.done() and len(times) < decisions:
            acts = {}
            for s, o in obs.items():
                if s != 0:
                    acts[s] = others.act(o)
                    continue
                back = self._rv.Observation.deserialize_from_base64(o.serialize_to_base64())
                if first:
                    x0, m0 = self._check_shape(o, "起動時の確かめ")
                    x1, m1 = self.adapter.features(back)
                    if not (np.array_equal(x0, x1) and np.array_equal(m0, m1)):
                        raise ModelShapeError("base64 に直して読み戻すと入力が変わる")
                    first = False
                t = time.perf_counter()
                acts[s] = self.player.act_batch([(0, 0, back)])[0]
                times.append(time.perf_counter() - t)
            obs = env.step(acts)
        times.sort()
        return {"decisions": len(times),
                "median_sec": times[len(times) // 2] if times else None,
                "max_sec": times[-1] if times else None}

    # ---- 対局 ----

    def describe(self) -> dict:
        return {"weights": str(self.path), "sha256": self.sha256, "policy_module": self.policy_module,
                "config": self.config, "step": self.step, "selfplay_iteration": self.iteration,
                "ruleset": self.ruleset}

    def new_game(self) -> None:
        self._resting = self.fatal is not None
        self._game_fallbacks = 0
        self.player.fallbacks = 0

    def end_game(self) -> None:
        if self.player.fallbacks:
            log.warning("この対局で、モデルの行動番号が合法手に当たらなかった回数: %d", self.player.fallbacks)

    def skip(self, observation_b64: str) -> None:
        """モデルに聞かずに返事をした手。記録を持たないので何もしない。"""

    def _rest(self, why: str) -> None:
        if not self._resting:
            log.warning("%s。この対局の残りはツモ切りで打ちます", why)
        self._resting = True

    def decide(self, observation_b64: str) -> dict:
        """observation（base64）から、モデルが選んだ手を MJAI の dict で返す。失敗したら例外。"""
        import json

        if self._resting:
            raise self._resting_exc()
        try:
            obs = self._rv.Observation.deserialize_from_base64(observation_b64)
        except Exception:
            # 記録を持たないので、次の手はまた試してよい。この手だけツモ切りにする
            log.warning("observation を読めませんでした。この手はツモ切りで返します")
            raise
        if not self._checked:
            try:
                self._check_shape(obs, "サーバーの最初の observation")
            except ModelShapeError as e:
                self.fatal = str(e)
                log.error("入力の形がモデルと合いません: %s。この実行ではもうモデルを使いません", e)
                self._rest("入力の形がモデルと合いません")
                raise self._resting_exc() from e
            self._checked = True

        action = self.player.act_batch([(0, obs.player_id, obs)])[0]
        ev = action.to_mjai()
        ev = dict(json.loads(ev) if isinstance(ev, str) else ev)
        ev.setdefault("actor", obs.player_id)
        if ev.get("type") == "dahai":
            ev["tsumogiri"] = obs.drawn_tile is not None and action.tile == obs.drawn_tile
        return ev
