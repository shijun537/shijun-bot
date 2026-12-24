"""局面を画像にする（Pillow が要る）。牌の絵は同じフォルダの tiles/ の PNG（oshijong.com の牌、CC BY 4.0。tiles/ATTRIBUTION.md）。

1つの局面 = 状況の文、場に見えている牌（4人の河・副露・ドラ表示牌）、手牌、選択肢の記号。
赤5は絵が無いので、手牌の下に文字で書く。
"""

from __future__ import annotations

from pathlib import Path

NAMES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + ["Ez", "Sz", "Wz", "Nz", "Pz", "Fz", "Cz"]
JA = [f"{n}{s}" for s in ("萬", "筒", "索") for n in range(1, 10)] + ["東", "南", "西", "北", "白", "發", "中"]
LETTERS = "ABCDEFGHIJKLMNOP"
TILES_DIR = Path(__file__).resolve().parent / "tiles"
CREDIT = "牌の絵: oshijong.com の牌生成（CC BY 4.0）"
FONT_CANDIDATES = ("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
                   "C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/msgothic.ttc",
                   "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")


def tile_ja(t):
    return JA[t]


class Canvas:
    def __init__(self, tiles_dir=None, width=1400, scale=0.5, font_path=None):
        from PIL import Image, ImageDraw, ImageFont
        self.Image, self.ImageFont = Image, ImageFont
        self.tiles_dir = Path(tiles_dir) if tiles_dir else TILES_DIR
        self.W, self.M, self.S = width, 40, scale
        self.font_path = font_path or next((f for f in FONT_CANDIDATES if Path(f).exists()), None)
        self.img = Image.new("RGB", (width, 8000), "white")
        self.d = ImageDraw.Draw(self.img)
        self.y = self.M
        self._cache = {}

    def font(self, n):
        if self.font_path:
            return self.ImageFont.truetype(self.font_path, n)
        return self.ImageFont.load_default()

    def tile(self, t, small=False):
        key = (t, small)
        if key not in self._cache:
            im = self.Image.open(self.tiles_dir / f"{NAMES[t]}.png").convert("RGBA")
            s = self.S * (0.6 if small else 1.0)
            self._cache[key] = im.resize((int(im.width * s), int(im.height * s)), self.Image.LANCZOS)
        return self._cache[key]

    def text(self, s, size=22, color=(40, 36, 60), x=None):
        f = self.font(size)
        x = self.M if x is None else x
        maxw = self.W - self.M - x
        for para in s.split("\n"):
            line = ""
            for ch in para:
                if self.d.textlength(line + ch, font=f) > maxw:
                    self.d.text((x, self.y), line, font=f, fill=color)
                    self.y += size + 6
                    line = ch
                else:
                    line += ch
            self.d.text((x, self.y), line, font=f, fill=color)
            self.y += size + 6

    def rule(self):
        self.y += 8
        self.d.line((self.M, self.y, self.W - self.M, self.y), fill=(210, 205, 230), width=2)
        self.y += 14

    def tiles_row(self, tiles, label="", small=False, marks=(), letters=None):
        """tiles: 牌の番号の並び。marks: 横向きの印（立直の宣言牌）を付ける位置。letters: 各牌の下に書く記号。"""
        x = self.M
        f = self.font(18)
        if label:
            self.d.text((x, self.y + 4), label, font=f, fill=(90, 90, 110))
            x += 150
        h = 0
        if not tiles:                      # 河がまだ無い席も、行の高さを取って「なし」と書く
            h = self.tile(0, small=True).height
            self.d.text((x, self.y + 4), "なし", font=f, fill=(150, 150, 160))
        for i, t in enumerate(tiles):
            im = self.tile(t, small)
            if x + im.width > self.W - self.M:
                x = self.M + (150 if label else 0)
                self.y += h + 6
            self.img.paste(im, (x, self.y), im)
            if i in marks:
                self.d.rectangle((x, self.y, x + im.width - 1, self.y + im.height - 1), outline=(200, 60, 60), width=3)
            if letters and letters[i]:
                tw = self.d.textlength(letters[i], font=f)
                self.d.text((x + (im.width - tw) / 2, self.y + im.height + 2), letters[i], font=f, fill=(110, 70, 200))
            x += im.width + 2
            h = max(h, im.height)
        self.y += h + (26 if letters else 8)

    def save(self, path):
        self.y += 10
        self.text(CREDIT + "　何も描かれていない牌は白です。", 14, (120, 120, 130))
        self.img.crop((0, 0, self.W, self.y + self.M)).save(path)


def hand_tiles(hand):
    return [t for t in range(34) for _ in range(hand[t])]


def discard_letters(hand):
    """打牌の選択肢: 手にある種類ごとに A, B, ...（牌の番号順）。{牌の番号: 記号} と、手牌の並びに付ける記号。"""
    kinds = [t for t in range(34) if hand[t]]
    code = {t: LETTERS[i] for i, t in enumerate(kinds)}
    seq = hand_tiles(hand)
    under = []
    seen = set()
    for t in seq:
        under.append(code[t] if t not in seen else "")
        seen.add(t)
    return code, under


SEAT_NAMES = ("自分", "下家", "対面", "上家")


def draw_position(cv, q):
    """q: bench.py / falsify.py の問の dict（hand, rivers, melds_others, dora（ドラの牌）, seat, header, body, options）。"""
    cv.text(q["header"], 26, (110, 70, 200))
    if q.get("body"):
        cv.text(q["body"], 20, (60, 60, 80))
    cv.tiles_row(list(q.get("dora", [])), label="ドラ", small=True)
    seat = q["seat"]
    for i in range(4):
        s = (seat + i) % 4
        riv = q["rivers"][s]
        marks = [j for j, (_, decl) in enumerate(riv) if decl]
        cv.tiles_row([t for t, _ in riv], label=f"{SEAT_NAMES[i]}の河", small=True, marks=marks)
        if q.get("melds_others") and i and q["melds_others"][s]:
            cv.tiles_row(q["melds_others"][s], label=f"{SEAT_NAMES[i]}の副露", small=True)
    if q.get("letters"):
        cv.tiles_row(hand_tiles(q["hand"]), label="手牌", letters=q["letters"])
    else:
        cv.tiles_row(hand_tiles(q["hand"]), label="手牌")
    if q.get("reds"):
        cv.text("赤5: " + "・".join(tile_ja(t) for t in q["reds"]), 18, (200, 60, 60))
    if q.get("options"):
        cv.text(q["options"], 22)
    cv.rule()
