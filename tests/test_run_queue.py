"""長い実行を順に回す道具（tools/run_queue.py）のテスト。本物の学習は動かさない（作り物の実行で、数秒）。

  python tests/test_run_queue.py
"""
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from run_queue import Queue  # noqa: E402


class Fake:
    """作り物の selfplay: --out の state.json の iteration を --set iterations=<目標> に進める。1回 3 時間かかったことにする。"""

    def __init__(self, root, fail_on=None):
        self.root, self.t, self.calls, self.fail_on = root, 0.0, [], fail_on

    def clock(self):
        self.t += 3 * 3600
        return self.t

    def run(self, cmd, cwd=None):
        self.calls.append(cmd)
        if self.fail_on and self.fail_on in cmd:
            return 2
        if "selfplay.train" in cmd:
            out = Path(cwd) / cmd[cmd.index("--out") + 1]
            target = int(cmd[-1 if cmd[-1] != "--resume" else -2].split("=")[1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "state.json").write_text(json.dumps({"iteration": target}))
        return 0


def test_cap_and_resume():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        q = {"weekly_hours": 10, "jobs": [
            {"name": "sp", "kind": "selfplay", "iterations": 100, "chunk": 20, "args": ["--out", "runs/sp", "--set", "seed=0"]},
            {"name": "dup", "kind": "cmd", "cmd": ["python", "-c", "pass"]}]}
        (root / "q.json").write_text(json.dumps(q))
        fake = Fake(root)
        week1 = dt.datetime(2026, 12, 21, 12)
        out = []
        r = Queue(root / "q.json", root, fake.clock, lambda: week1, fake.run, out.append).main()
        assert r == "cap", out
        assert json.loads((root / "runs/sp/state.json").read_text())["iteration"] == 80   # 3時間×4回で上限 10 を超える
        assert "--resume" not in fake.calls[0] and "--resume" in fake.calls[1]
        assert fake.calls[0][-1] == "iterations=20" and fake.calls[3][-1] == "--resume"
        led = json.loads((root / "runs/pc_hours.json").read_text())
        assert led == {"2026-W52": 12.0}, led
        # 次の週: 続きから最後まで回り、cmd の実行も済む
        week2 = dt.datetime(2026, 12, 28, 12)
        r = Queue(root / "q.json", root, fake.clock, lambda: week2, fake.run, out.append).main()
        assert r == "done", out
        assert json.loads((root / "runs/sp/state.json").read_text())["iteration"] == 100
        assert (root / "runs/queue_done/dup").exists()
        n = len(fake.calls)
        assert Queue(root / "q.json", root, fake.clock, lambda: week2, fake.run, out.append).main() == "done"
        assert len(fake.calls) == n                                  # 済んだものはもう回さない
        st = Queue(root / "q.json", root, fake.clock, lambda: week2, fake.run, out.append).status()
        assert st == [("sp", "100 / 100 回"), ("dup", "済み")], st
    print("上限で止まり、次の週に続きから: OK")


def test_failure_stops():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        q = {"weekly_hours": 40, "jobs": [
            {"name": "a", "kind": "cmd", "cmd": ["python", "-c", "boom"]},
            {"name": "b", "kind": "cmd", "cmd": ["python", "-c", "pass"]}]}
        (root / "q.json").write_text(json.dumps(q))
        fake = Fake(root, fail_on="boom")
        out = []
        assert Queue(root / "q.json", root, fake.clock, dt.datetime.now, fake.run, out.append).main() == "failed"
        assert len(fake.calls) == 1 and not (root / "runs/queue_done/a").exists()
        try:
            (root / "q2.json").write_text(json.dumps({"jobs": []}))
            Queue(root / "q2.json", root)
            raise AssertionError("上限の無い queue.json を受け付けた")
        except SystemExit:
            pass
    print("失敗で止まり、上限の書き忘れを止める: OK")


if __name__ == "__main__":
    test_cap_and_resume()
    test_failure_stops()
    print("すべて OK")
