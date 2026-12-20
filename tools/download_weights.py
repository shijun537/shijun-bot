"""pxr-mahjong の学習済みの重みを先にダウンロードしておく（約29MB、初回だけ）。

  python tools/download_weights.py

重みはこのリポジトリには入れません（ライセンスが CC BY-NC 4.0 のため、配布元から各自で取得します）。
保存先は ~/.cache/pxr-mahjong/models です。bot.py は起動時に同じ場所を見るので、
ここで取得しておけば最初の対局の前に待たされません（取得していなくても bot.py が自動で取得します）。
大きさと MD5 は pxr-mahjong の一覧と照らし合わせて確かめます。
"""
import sys


def main():
    try:
        from pxr_mahjong.paths import default_model, model_path, models
    except ImportError:
        print("pxr-mahjong が入っていません。README の手順でインストールしてください。", file=sys.stderr)
        sys.exit(1)
    name = sys.argv[1] if len(sys.argv) > 1 else default_model()
    path = model_path(name)  # 無ければダウンロードし、大きさと MD5 を確かめる
    e = models()[name]
    print(f"重み {name} を確かめました: {path}（{e['size'] / 1e6:.1f} MB）")
    print("この重みは Shintaro Minami 氏の pxr-mahjong のもので、CC BY-NC 4.0（非営利・作者表示）です。")


if __name__ == "__main__":
    main()
