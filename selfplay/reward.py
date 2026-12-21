"""自己対戦の終局の報酬。torch も riichienv も使わない計算だけのモジュールです。

reward_mode
  rank    : 順位だけ（rank_reward[順位-1]）。これまでどおりの初期値
  uma_oka : 順位点（ウマ・オカ込みの素点の精算）× placement_scale

順位点（1000点を1とする）= (最終持ち点 - 返し点) / 1000 + ウマ[順位-1] + (1位ならオカ)
オカ = (返し点 - 配給原点) × 4 / 1000。4人の合計は 0 になります（持ち点の合計が 配給原点×4 のとき）。
"""

import sys


def oka_points(cfg):
    return (cfg["return_points"] - cfg["start_points"]) * 4 / 1000


def placement_points(rank, score, cfg):
    """rank は 1〜4、score は最終の持ち点。"""
    pts = (score - cfg["return_points"]) / 1000 + cfg["uma"][rank - 1]
    if rank == 1:
        pts += oka_points(cfg)
    return pts


def final_reward(rank, score, cfg):
    if cfg["reward_mode"] == "rank":
        return cfg["rank_reward"][rank - 1]
    return placement_points(rank, score, cfg) * cfg["placement_scale"]


def check_reward(cfg):
    """設定がそろっているかを確かめ、画面に出す説明を返す。そろっていなければ止める。"""
    mode = cfg["reward_mode"]
    if mode == "rank":
        return "順位だけ（" + " / ".join(f"{r:+.3g}" for r in cfg["rank_reward"]) + "）"
    if mode != "uma_oka":
        sys.exit(f"reward_mode は rank か uma_oka です（{mode!r} が入っています）")
    uma = cfg["uma"]
    if not uma or len(uma) != 4:
        sys.exit("reward_mode が uma_oka なのに、ウマ（uma）が入っていません。"
                 '--set uma="[30, 10, -10, -30]" のように 1位〜4位の4つの値（1000点を1とする）を入れてください。')
    if abs(sum(uma)) > 1e-9:
        sys.exit(f"ウマの合計が 0 になっていません（{uma}）")
    if cfg["return_points"] is None:
        sys.exit("reward_mode が uma_oka なのに、返し点（return_points）が入っていません。"
                 "オカが無いルールなら配給原点と同じ値（--set return_points=25000）を入れてください。")
    if cfg["return_points"] < cfg["start_points"]:
        sys.exit("返し点（return_points）が配給原点（start_points）より小さくなっています")
    return (f"順位点（配給原点 {cfg['start_points']}・返し点 {cfg['return_points']}・"
            f"ウマ {'/'.join(f'{u:+g}' for u in uma)}・オカ {oka_points(cfg):+g}、× {cfg['placement_scale']:g}）")


def mean_placement_points(rank_counts, mean_score, games, cfg):
    """評価の結果（順位の内訳と平均の最終持ち点）から、1半荘あたりの平均順位点を出す。"""
    if not games or mean_score is None:
        return None
    uma_part = sum(cfg["uma"][k - 1] * rank_counts.get(str(k), 0) for k in range(1, 5)) / games
    oka_part = oka_points(cfg) * rank_counts.get("1", 0) / games
    return (mean_score - cfg["return_points"]) / 1000 + uma_part + oka_part
