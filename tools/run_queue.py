"""PC で長い実行を順番に回す（1週間に使う時間の上限つき）。holojan/loops.md の E9 など。

  python tools/run_queue.py runs/queue.json            # 並んだ実行を上から順に。止めても同じコマンドで続きから
  python tools/run_queue.py runs/queue.json --status   # どこまで済んだかと、今週使った時間だけを見る

queue.json の例:
  {
    "weekly_hours": 40,
    "jobs": [
      {"name": "s2-R1-s0", "kind": "selfplay", "iterations": 200, "chunk": 20,
       "args": ["--config", "selfplay/configs/holojan_rtx4060.json", "--init", "runs/hj-imit-1220/best.pt",
                "--out", "runs/hj-sp-R1-s0", "--set", "seed=0"]},
      {"name": "dup-r1-r2", "kind": "cmd",
       "cmd": ["python", "-m", "training.duplicate", "--a", "...", "--b", "...", "--jobs", "10", "--out", "runs/dup.json"]}
    ]
  }

- selfplay: selfplay.train を chunk 回ずつ（--set iterations=<目標>、2回目からは --resume）回し、
  区切りごとに今週の時間を見て、上限に達していたら止める。区切りは保存と評価の区切り（設定の save_every × eval_every、
  ホロじゃんの設定では 20 回）の倍数にする。途中から続けると対局の組み方の乱数が新しく始まるので、
  比べる2つの案は同じ chunk で回す（1回で通した実行とは同じにならない）。
- cmd: コマンドを1回だけ実行する（始める前に上限を見る。途中では止めない）。済んだら runs/queue_done/<名前> を作る。
- 使った時間は runs/pc_hours.json に週（ISO 週、この PC の時刻）ごとに足す。
- 子のコマンドが失敗したら、そこで止める（次の実行に進まない）。
- 上限は Shijun さんが決める（holojan/loops.md の 2.7）。
- "deadline"（この PC の時刻、例 "2026-12-22T08:00"）を置くと、その時刻を過ぎたら次の区切り・次の実行に入らずに止まる。
  selfplay は、直前の区切りにかかった時間を足すと締め切りを過ぎるときも、次の区切りに入らない。
  cmd は "max_hours"（見込みの最長）を置くと、それを足して締め切りを過ぎるときは始めない。走っている実行は途中で止めない。
"""

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def week_key(now):
    y, w, _ = now.isocalendar()
    return f"{y}-W{w:02d}"


def load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def arg_value(args, flag):
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
    return None


def selfplay_done(job, root):
    out = root / arg_value(job["args"], "--out")
    return load_json(out / "state.json", {}).get("iteration", 0)


class Queue:
    def __init__(self, queue_path, root=ROOT, clock=time.time, today=dt.datetime.now, runner=subprocess.call,
                 log=print):
        self.q = load_json(queue_path, None)
        if not self.q or "jobs" not in self.q:
            raise SystemExit(f"{queue_path} を読めません（jobs が要ります）")
        if not self.q.get("weekly_hours"):
            raise SystemExit("weekly_hours（1週間に使う時間の上限）を queue.json に書いてください")
        self.root, self.clock, self.today, self.runner, self.log = Path(root), clock, today, runner, log
        self.ledger_path = self.root / self.q.get("ledger", "runs/pc_hours.json")
        self.done_dir = self.root / "runs" / "queue_done"

    def used(self):
        return load_json(self.ledger_path, {}).get(week_key(self.today()), 0.0)

    def add_hours(self, hours):
        led = load_json(self.ledger_path, {})
        k = week_key(self.today())
        led[k] = round(led.get(k, 0.0) + hours, 4)
        save_json(self.ledger_path, led)

    def over_cap(self):
        return self.used() >= self.q["weekly_hours"]

    def past_deadline(self, need_hours=0.0):
        """締め切り（queue の "deadline"）までに need_hours 時間が残っていなければ True。"""
        d = self.q.get("deadline")
        if not d:
            return False
        return self.today() + dt.timedelta(hours=need_hours) > dt.datetime.fromisoformat(d)

    def run(self, cmd, name):
        self.log(f"[{name}] {' '.join(map(str, cmd))}")
        t0 = self.clock()
        code = self.runner(cmd, cwd=str(self.root))
        hours = (self.clock() - t0) / 3600
        self.last_hours = hours
        self.add_hours(hours)
        self.log(f"[{name}] 終了コード {code}、{hours:.2f} 時間（今週 {self.used():.2f} / {self.q['weekly_hours']} 時間）")
        return code

    def status(self):
        rows = []
        for job in self.q["jobs"]:
            if job["kind"] == "selfplay":
                rows.append((job["name"], f"{selfplay_done(job, self.root)} / {job['iterations']} 回"))
            else:
                rows.append((job["name"], "済み" if (self.done_dir / job["name"]).exists() else "まだ"))
        return rows

    def main(self):
        """戻り値: "done"（全部済んだ）、"cap"（今週の上限）、"deadline"（締め切り）、"failed"（子が失敗）。"""
        for job in self.q["jobs"]:
            name = job["name"]
            if job["kind"] == "selfplay":
                total, chunk = int(job["iterations"]), int(job.get("chunk", 20))
                last_hours = 0.0
                while True:
                    done = selfplay_done(job, self.root)
                    if done >= total:
                        break
                    if self.over_cap():
                        self.log(f"今週の上限 {self.q['weekly_hours']} 時間に達しました。{name} は {done} 回まで。"
                                 "来週、同じコマンドで続きから回ります。")
                        return "cap"
                    if self.past_deadline(last_hours):
                        self.log(f"締め切り {self.q['deadline']} までに次の区切りが終わらない見込みなので止めます。"
                                 f"{name} は {done} 回まで。同じコマンドで続きから回ります。")
                        return "deadline"
                    target = min(done + chunk, total)
                    cmd = [sys.executable, "-m", job.get("module", "selfplay.train"), *job["args"],
                           "--set", f"iterations={target}"]
                    if done > 0 or (self.root / arg_value(job["args"], "--out") / "state.json").exists():
                        cmd.append("--resume")
                    code = self.run(cmd, name)
                    last_hours = self.last_hours
                    if code != 0:
                        self.log(f"{name} が失敗しました。ここで止めます（holojan/loops.md の報告の形で返してください）。")
                        return "failed"
                    if selfplay_done(job, self.root) < target:
                        self.log(f"{name} が {target} 回まで進みませんでした。ここで止めます。")
                        return "failed"
            else:
                mark = self.done_dir / name
                if mark.exists():
                    continue
                if self.over_cap():
                    self.log(f"今週の上限 {self.q['weekly_hours']} 時間に達しました。{name} は来週に回ります。")
                    return "cap"
                if self.past_deadline(float(job.get("max_hours", 0))):
                    self.log(f"締め切り {self.q['deadline']} までに {name} が終わらない見込み（または過ぎた）ので止めます。"
                             "同じコマンドで続きから回ります。")
                    return "deadline"
                cmd = [sys.executable if c == "python" else c for c in job["cmd"]]
                if self.run(cmd, name) != 0:
                    self.log(f"{name} が失敗しました。ここで止めます。")
                    return "failed"
                mark.parent.mkdir(parents=True, exist_ok=True)
                mark.write_text(self.today().isoformat(), encoding="utf-8")
        self.log("並んだ実行はすべて済みました。")
        return "done"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queue", type=Path)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)
    q = Queue(args.queue)
    if args.status:
        for name, st in q.status():
            print(f"{name}: {st}")
        print(f"今週（{week_key(q.today())}）使った時間: {q.used():.2f} / {q.q['weekly_hours']} 時間")
        return "status"
    res = q.main()
    sys.exit({"done": 0, "cap": 0, "deadline": 0, "failed": 1}[res])


if __name__ == "__main__":
    main()
