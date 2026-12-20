"""ホロじゃんの「切り上げ満貫」を入れた riichienv を作って、今の Python に入れる。

  python tools/build_riichienv_kiriage.py            作って入れる（初回は数分〜十数分）
  python tools/build_riichienv_kiriage.py --check    入っている riichienv が切り上げ満貫か確かめるだけ
  python tools/build_riichienv_kiriage.py --no-install   作るだけ（build/ に wheel ができる）

やること:
  1. RiichiEnv の決まった版（RIICHIENV_VERSION）のソースを build/ に取ってくる
  2. patches/ の差分を当てる（30符4翻・60符3翻を満貫にする）
  3. 版名を「0.4.12+kiriage」のように変えて wheel を作り、今の Python に入れる
  4. 30符4翻のロンが子 8000点・親 12000点になるかを確かめる

Rust（rustup）と Git が要ります。手順は docs/HOLOJAN.md を見てください。
この版を入れた Python では、天鳳ルールの対局（evaluate.py や模擬サーバー）も切り上げ満貫で計算されます。
ホロじゃん用には別の仮想環境（.venv-holojan など）を作って入れてください。

riichienv は Apache-2.0 です。ここで作るのは、その score.rs と tests.rs を書き換えた改変版です（NOTICE.md）。
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

RIICHIENV_VERSION = "0.4.12"
REPO_URL = "https://github.com/smly/RiichiEnv.git"
ROOT = Path(__file__).resolve().parents[1]

CHECK_CODE = """
from importlib.metadata import version
from riichienv import calculate_score
cases = [((4, 30, False, False), 8000), ((4, 30, True, False), 12000),
         ((3, 60, False, False), 8000), ((3, 60, True, False), 12000),
         ((4, 25, False, False), 6400)]
bad = [(a, calculate_score(*a, 0, 4).pay_ron, want) for a, want in cases
       if calculate_score(*a, 0, 4).pay_ron != want]
print("riichienv", version("riichienv"))
for a, got, want in bad:
    print(f"  {a[1]}符{a[0]}翻 {'親' if a[2] else '子'}のロン: {got}点（期待は {want}点）")
raise SystemExit(1 if bad else 0)
"""


def run(cmd, **kw):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def check_installed():
    """入っている riichienv で切り上げ満貫になっていれば True。"""
    r = subprocess.run([sys.executable, "-c", CHECK_CODE])
    if r.returncode == 0:
        print("切り上げ満貫: OK（30符4翻のロンは子 8000点・親 12000点）")
        return True
    print("切り上げ満貫になっていません。公式版の riichienv が入っているか、入れ直しで上書きされています。")
    return False


def need(tool, hint):
    if shutil.which(tool) is None:
        sys.exit(f"{tool} が見つかりません。{hint}（docs/HOLOJAN.md の手順1）")


def build(version, patch, work, install):
    need("git", "Git を入れてください")
    need("cargo", "Rust を rustup で入れ、ターミナルを開き直してください")
    if not patch.exists():
        sys.exit(f"差分のファイルがありません: {patch}")

    if work.exists():
        shutil.rmtree(work)
    work.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "--depth", "1", "--branch", f"v{version}", REPO_URL, work])

    try:
        run(["git", "-C", work, "apply", "--check", patch.resolve()])
    except subprocess.CalledProcessError:
        sys.exit(f"差分が riichienv {version} に当たりませんでした。版が変わって score.rs が書き換わった可能性があります。"
                 "docs/HOLOJAN.md の「riichienv が新しくなったとき」を見てください。")
    run(["git", "-C", work, "apply", patch.resolve()])

    # 版名に +kiriage を付けて、公式版と見分けられるようにする
    pyproject = work / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    text, n = re.subn(r'(?m)^version = "([^"]+)"$', rf'version = "\1+kiriage"', text, count=1)
    if n != 1:
        sys.exit("pyproject.toml の version の行が見つかりませんでした。")
    pyproject.write_text(text, encoding="utf-8")

    dist = work / "dist"
    run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", dist, work])
    wheels = sorted(dist.glob("riichienv-*.whl"))
    if not wheels:
        sys.exit("wheel ができませんでした。上のエラーを見てください。")
    print(f"できた wheel: {wheels[-1]}")
    if not install:
        return True

    # 公式版を置き換える。依存（pyyaml など）は足りないものだけ入れる
    run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", wheels[-1]])
    run([sys.executable, "-m", "pip", "install", wheels[-1]])
    return check_installed()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="入っている riichienv を確かめるだけ")
    ap.add_argument("--no-install", action="store_true", help="wheel を作るだけで入れない")
    ap.add_argument("--version", default=RIICHIENV_VERSION, help=f"riichienv の版（初期値 {RIICHIENV_VERSION}）")
    ap.add_argument("--patch", type=Path, default=None, help="当てる差分（初期値は patches/ の同じ版のもの）")
    args = ap.parse_args(argv)

    if args.check:
        sys.exit(0 if check_installed() else 1)

    patch = args.patch or ROOT / "patches" / f"riichienv-{args.version}-kiriage-mangan.patch"
    if args.patch is None and not patch.exists():
        patch = ROOT / "patches" / f"riichienv-{RIICHIENV_VERSION}-kiriage-mangan.patch"
        print(f"riichienv {args.version} 用の差分が無いので、{patch.name} を試します。")
    if sys.prefix == sys.base_prefix and not args.no_install:
        print("注意: 仮想環境の外の Python に入れようとしています。ホロじゃん用の仮想環境を有効にしてから実行してください。")
    ok = build(args.version, patch, ROOT / "build" / f"riichienv-{args.version}-kiriage", not args.no_install)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
