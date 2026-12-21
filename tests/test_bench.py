"""自己対戦の速さを測る道具（tools/bench_selfplay.py）が最後まで動くかを確かめる（ネット接続なし、1分ほど）。

  python tests/test_bench.py

速さの値は確かめません。数え方（半荘の数・判断の数・時間の内訳）の辻褄だけを見ます。
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import bench_selfplay  # noqa: E402


def check(s, games):
    assert s["hanchan_finished"] == games, s
    assert s["hanchan_unfinished_at_stop"] == 0, s
    assert s["decisions"] > 0 and s["decisions_per_hanchan"] > 0, s
    assert abs(sum(s["time_share"].values()) - 1) < 0.01, s["time_share"]


def check_fp16_mask():
    """GPU の --fp16 と同じく半精度にしたモデルで、合法でない手を消せること（-1e9 は半精度で表せない）。"""
    import torch
    from training.model import PRESETS, PolicyNet
    model = PolicyNet(**PRESETS["tiny"]).eval()
    x = torch.randn(4, 215, 34)
    mask = torch.zeros(4, 82, dtype=torch.bool)
    mask[:, :5] = True
    with torch.no_grad():
        full = model(x, mask)
        assert (full[~mask] == -1e9).all()            # float32 は今まで通り
        half = model.half()(x.half(), mask).float()
    assert torch.isfinite(half).all()
    assert (half.argmax(1) < 5).all() and torch.softmax(half, 1)[~mask].max() == 0


def main():
    check_fp16_mask()
    print("半精度での合法手のマスク: OK")

    s = bench_selfplay.main(["--preset", "tiny", "--games", "2", "--parallel", "2", "--threads", "1"])
    check(s, 2)
    assert s["mean_batch"] >= 1 and s["time_share"]["inference"] > 0
    print("1プロセス・2卓同時: OK")

    s = bench_selfplay.main(["--policy", "random", "--games", "1", "--extra-feature", "riichienv-shanten"])
    check(s, 1)
    assert s["time_share"]["extra"] > 0 and s["time_share"]["inference"] == 0
    print("モデルなし・追加の特徴量: OK")

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "bench.json"
        s = bench_selfplay.main(["--preset", "tiny", "--games", "3", "--workers", "2", "--out", str(out)])
        check(s, 3)
        assert out.exists()
    print("2プロセス: OK")

    s = bench_selfplay.main(["--preset", "tiny", "--seconds", "2"])
    assert s["decisions"] > 0 and s["wall_seconds"] >= 1.9, s
    print("時間を決めて測る: OK")
    print("すべて OK")


if __name__ == "__main__":
    main()
