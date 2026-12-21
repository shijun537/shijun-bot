"""ホロじゃんのランク戦ルールにいちばん近い RiichiEnv の設定。

  from training.holojan import holojan_rule, make_env, kiriage_enabled
  env = make_env(seed=0, require_kiriage=True)

雀魂の設定（GameRule.default_mjsoul()）から、国士無双十三面待ちだけをシングル役満に戻したものです。
これで次の点がホロじゃんと同じになります（docs/HOLOJAN.md）。

- ダブロン・トリロンあり（三家和の流局なし）、積み棒と供託は上家取り、親が和了者にいれば連荘
- ダブル役満は四暗刻単騎・大四喜・純正九蓮宝燈の3つだけ
- 国士無双は暗槓も槍槓できる
- 包（大三元・大四喜）がほかの役満と複合したとき、包の人が払うのは包の役満の分だけ

切り上げ満貫は GameRule では設定できません。tools/build_riichienv_kiriage.py で作った版を
入れたときだけ有効になります（kiriage_enabled() で確かめられます）。

RiichiLab のランク戦は天鳳ルールです。ランク戦用の学習や評価には GameRule.default_tenhou() を使ってください。
"""


def holojan_rule():
    """ホロじゃんに近い GameRule を返す。"""
    from riichienv import GameRule
    rule = GameRule.default_mjsoul()
    rule.is_kokushi_musou_13machi_double = False  # ホロじゃんは国士十三面をダブル役満にしない
    return rule


def kiriage_enabled():
    """入っている riichienv が切り上げ満貫（30符4翻・60符3翻 = 満貫）なら True。"""
    from riichienv import calculate_score
    return calculate_score(4, 30, False, False, 0, 4).pay_ron == 8000


def make_env(seed=None, game_mode="4p-red-half", require_kiriage=False):
    """ホロじゃんに近い設定の RiichiEnv を作る。

    require_kiriage=True のときは、切り上げ満貫の版が入っていなければ止める。
    """
    if require_kiriage and not kiriage_enabled():
        raise RuntimeError("切り上げ満貫の riichienv が入っていません。"
                           "python tools/build_riichienv_kiriage.py で作って入れてください（docs/HOLOJAN.md）。")
    from riichienv import RiichiEnv
    return RiichiEnv(game_mode=game_mode, rule=holojan_rule(), seed=seed)
