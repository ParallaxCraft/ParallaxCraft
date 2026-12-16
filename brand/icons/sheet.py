#!/usr/bin/env python3
"""Makes `sheet.png`: every icon of `svg/` at 16, 20 and 24 px on a light and a dark ground.

    python3 brand/icons/sheet.py

It needs Pillow and the `resvg` program on the path (`cargo install resvg`; the app draws with
the same library).

It draws an icon as the app does: the parts of the root are split into runs by colour (a part
with the class `accent`, or the ink), each run is rasterised alone, its coverage is tinted with
its colour, and the runs are laid over each other in the order of the file. Every stroke width
is scaled from the width the files are drawn with to the icon stroke of the theme.

The sheet is for judging the drawings. Its colours are those of the app's default theme, light
and dark, read from the app's window; the app itself takes the ink and the accent from the theme
in use.
"""

import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SVG ="http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)

# The icon stroke of the theme as a share of the icon's side (`stroke.icon`), the width the
# files are drawn with, and the side of their view box.
STROKE_SHARE = 0.0729
DRAWN_STROKE = 2.0
VIEW = 24.0

SIZES = (16, 20, 24)
GROUNDS = (
    {"ground": (240, 240, 240), "ink": (20, 20, 20), "accent": (55, 142, 240), "text": (75, 75, 75)},
    {"ground": (83, 83, 83), "ink": (238, 238, 238), "accent": (55, 142, 240), "text": (200, 200, 200)},
)


def runs_of(svg):
    """The colour runs of an icon in the order of the file: (colour name, document)."""
    root = ET.fromstring(svg)
    runs = []
    for part in root:
        colour = "accent" if "accent" in (part.get("class") or "").split() else "ink"
        if runs and runs[-1][0] == colour:
            runs[-1][1].append(part)
        else:
            runs.append((colour, [part]))
    documents = []
    for colour, parts in runs:
        document = ET.Element(root.tag, root.attrib)
        document.extend(parts)
        documents.append((colour, ET.tostring(document, encoding="unicode")))
    return documents


def with_theme_stroke(svg):
    """`svg` with every stroke width scaled to the icon stroke of the theme."""
    factor = STROKE_SHARE * VIEW / DRAWN_STROKE
    mark = 'stroke-width="'
    pieces = svg.split(mark)
    out = [pieces[0]]
    for piece in pieces[1:]:
        width, rest = piece.split('"', 1)
        out.append(f'{mark}{float(width) * factor:.3f}"{rest}')
    return "".join(out)


def coverage(svg, side, folder):
    """The coverage of `svg` at `side` x `side` pixels."""
    source, drawn = Path(folder) / "run.svg", Path(folder) / "run.png"
    source.write_text(with_theme_stroke(svg))
    subprocess.run(
        ["resvg", str(source), str(drawn), "-w", str(side), "-h", str(side)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    with Image.open(drawn) as image:
        return image.convert("RGBA").getchannel("A")


def icon(svg, side, ground, folder):
    image = Image.new("RGB", (side, side), ground["ground"])
    for colour, document in runs_of(svg):
        image.paste(Image.new("RGB", (side, side), ground[colour]), (0, 0), coverage(document, side, folder))
    return image


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def sheet(files):
    """Two columns of rows: the name, then the sizes on the light and on the dark ground."""
    pad, name, row, head, gap = 14, 150, 34, 30, 10
    half = sum(SIZES) + gap * len(SIZES) + pad
    column = name + 2 * half
    rows = (len(files) + 1) // 2
    image = Image.new("RGB", (2 * column + pad, head + rows * row + pad), GROUNDS[0]["ground"])
    draw = ImageDraw.Draw(image)
    for c in range(2):
        left = pad + c * column + name
        draw.rectangle([left + half - 6, 0, left + 2 * half - 8, image.height], fill=GROUNDS[1]["ground"])
        for g, ground in enumerate(GROUNDS):
            x = left + g * half
            for side in SIZES:
                draw.text((x + 2, 8), str(side), fill=ground["text"], font=font(11))
                x += side + gap
    with tempfile.TemporaryDirectory() as folder:
        for i, file in enumerate(files):
            svg = file.read_text()
            x, y = pad + (i // rows) * column, head + (i % rows) * row
            draw.text((x, y + 6), file.stem, fill=GROUNDS[0]["text"], font=font(11))
            for g, ground in enumerate(GROUNDS):
                at = x + name + g * half
                for side in SIZES:
                    image.paste(icon(svg, side, ground, folder), (at, y + (max(SIZES) - side) // 2))
                    at += side + gap
    return image


if __name__ == "__main__":
    sheet(sorted((HERE / "svg").glob("*.svg"))).save(HERE / "sheet.png", optimize=True)
