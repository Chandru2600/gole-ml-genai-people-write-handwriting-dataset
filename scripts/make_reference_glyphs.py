"""Render reference glyphs app/reference/00.png .. 99.png for the
handwriting collection app, so volunteers can see the printed Gole glyph
for each digit pair before writing it by hand.

Glyphs are rendered unmodified from the official GoleStandard PUA font
(pair p is codepoint chr(0xE441 + p)); no glyph shape is altered,
hand-drawn, or AI-generated. The font file itself is NOT copied into
this repository - install it first, e.g.:

    npm install @gole-number-system/gole-core

which bundles @esetu-solutions/gole-number-system-fonts, giving
node_modules/@esetu-solutions/gole-number-system-fonts/fonts/PUA/GoleStandard_PUA.ttf
(if that path is missing, `npm install @esetu-solutions/gole-number-system-fonts`
installs the fonts package directly at the same relative location).

Usage:
    python3 scripts/make_reference_glyphs.py [--font PATH] [--out DIR] [--size PX]

The font path can also be set with the GOLE_PUA_TTF environment variable.
Pillow is the only dependency.

Attribution: Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
Licence: Gole Number System Community Licence v1.0
(https://www.esetu.in/gole-number-system/licence) - symbol artwork may be
redistributed only in unmodified form, with attribution and the licence;
see app/reference/ATTRIBUTION.md. Copyright © 2026 eSetu Solutions
Private Limited.
"""
import argparse
import os
import sys

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FONT_REL = os.path.join(
    "node_modules", "@esetu-solutions", "gole-number-system-fonts",
    "fonts", "PUA", "GoleStandard_PUA.ttf")


def find_font(explicit):
    """Resolve the PUA font path: --font, $GOLE_PUA_TTF, then the default
    node_modules location relative to the repo root and the cwd."""
    candidates = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("GOLE_PUA_TTF"):
        candidates.append(os.environ["GOLE_PUA_TTF"])
    candidates.append(os.path.join(REPO_ROOT, DEFAULT_FONT_REL))
    candidates.append(os.path.join(os.getcwd(), DEFAULT_FONT_REL))
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    raise SystemExit(
        "GoleStandard PUA font not found. Tried:\n  " +
        "\n  ".join(candidates) +
        "\nInstall it with `npm install @gole-number-system/gole-core` "
        "(bundles @esetu-solutions/gole-number-system-fonts), or pass "
        "--font PATH / set GOLE_PUA_TTF.")


def render_reference(pair, font_path, size=256):
    """One reference image: unmodified glyph, black on white, centred."""
    ch = chr(0xE441 + pair)
    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, int(size * 0.92))
    bbox = draw.textbbox((0, 0), ch, font=font)
    draw.text(((size - (bbox[2] - bbox[0])) / 2 - bbox[0],
               (size - (bbox[3] - bbox[1])) / 2 - bbox[1]),
              ch, font=font, fill=0)
    if min(img.getdata()) > 128:  # blank render = wrong font/codepoint
        raise SystemExit(f"pair {pair:02d} rendered blank - is {font_path} "
                         "really the GoleStandard PUA font?")
    return img


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font", default=None,
                        help="path to GoleStandard_PUA.ttf "
                             "(default: $GOLE_PUA_TTF or node_modules/...)")
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "app",
                                                      "reference"),
                        help="output directory (default: app/reference)")
    parser.add_argument("--size", type=int, default=256,
                        help="image size in px, square (default: 256)")
    args = parser.parse_args(argv)

    font_path = find_font(args.font)
    os.makedirs(args.out, exist_ok=True)
    for pair in range(100):
        img = render_reference(pair, font_path, args.size)
        img.save(os.path.join(args.out, f"{pair:02d}.png"))
    print(f"wrote 100 reference glyphs (00.png..99.png, {args.size}x"
          f"{args.size}) to {args.out} using {font_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
