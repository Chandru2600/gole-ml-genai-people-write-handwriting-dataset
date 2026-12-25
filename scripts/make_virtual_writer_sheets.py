"""Per-profile contact sheets + gallery for the 35 virtual writers.

Inputs (repo-relative by default, not redistributed): the synthetic
datasets data/handwriting_synth.npz (SYN001-SYN030, from
scripts/gen_handwriting.py) and data/handwriting_synth_unseen031_035.npz
(SYN031-SYN035, from scripts/q3_virtual_writers.py), plus
results/q3_virtual_writers.json for style descriptors. Outputs:
results/virtual_writers/SYNxxx_contact_sheet.png and
results/q3_virtual_writer_gallery.png. All profiles are synthetic;
genuine writers = 0.

Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fonts():
    for bold, regular in (("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"),
                          ("arialbd.ttf", "arial.ttf")):
        try:
            return (ImageFont.truetype(bold, 22),
                    ImageFont.truetype(regular, 15))
        except Exception:
            continue
    return ImageFont.load_default(), ImageFont.load_default()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path,
                        default=REPO_ROOT / "data",
                        help="directory with handwriting_synth*.npz "
                             "(default: <repo>/data)")
    parser.add_argument("--results-dir", type=Path,
                        default=REPO_ROOT / "results",
                        help="output directory (default: <repo>/results)")
    args = parser.parse_args(argv)
    hw_path = args.data_dir / "handwriting_synth.npz"
    un_path = args.data_dir / "handwriting_synth_unseen031_035.npz"
    vw_path = args.results_dir / "q3_virtual_writers.json"
    missing = [p for p in (hw_path, un_path, vw_path) if not p.is_file()]
    if missing:
        print("Missing required input(s):", file=sys.stderr)
        for p in missing:
            print(f"  {p}", file=sys.stderr)
        print("Setup: run `python scripts/gen_handwriting.py` (needs the "
              "official font, see README) then "
              "`python scripts/q3_virtual_writers.py`, or pass "
              "--data-dir/--results-dir pointing at existing files.",
              file=sys.stderr)
        return 2
    hw = np.load(hw_path)
    un = np.load(un_path)
    X = np.concatenate([hw["X"], un["X"]])
    y = np.concatenate([hw["y"], un["y"]])
    p = np.concatenate([hw["profile"], un["profile"]])
    vw = json.loads(vw_path.read_text())
    desc = {d["profile_id"]: d["style_descriptor"]
            for d in vw["profiles_SYN001_030"]}
    desc.update({d["profile_id"]: d["archetype"]
                 for d in vw["unseen_profiles_SYN031_035"]})
    font, small = _fonts()

    def glyph(i, size=72):
        a = ((1 - X[i, :, :, 0]) * 255).astype(np.uint8)
        return Image.fromarray(a).resize((size, size), Image.NEAREST)

    out_dir = args.results_dir / "virtual_writers"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pi in range(35):
        pid = f"SYN{pi + 1:03d}"
        sheet = Image.new("RGB", (10 * 76 + 8, 10 * 92 + 70), "white")
        d = ImageDraw.Draw(sheet)
        d.text((8, 6), f"{pid} virtual writer (synthetic, NOT human)",
               fill=(18, 53, 91), font=font)
        d.text((8, 36), desc[pid][:95], fill=(15, 118, 110), font=small)
        for pair in range(100):
            i = np.where((p == pi) & (y == pair))[0][0]
            x = 8 + (pair % 10) * 76
            yy = 64 + (pair // 10) * 92
            sheet.paste(glyph(i), (x, yy))
            d.text((x + 24, yy + 73), f"{pair:02d}", fill=(0, 0, 0),
                   font=small)
        sheet.save(out_dir / f"{pid}_contact_sheet.png")
        print(pid)
    # gallery 35 rows x 8 pairs
    pairs = [1, 11, 26, 37, 44, 55, 68, 91]
    W = 150 + 8 * 80
    H = 70 + 35 * 80
    g = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(g)
    d.text((8, 6), "Virtual-writer gallery - 35 synthetic profiles "
                   "(SYN031-035 unseen)", fill=(18, 53, 91), font=font)
    d.text((8, 36), "NOT human volunteers; genuine writers = 0",
           fill=(15, 118, 110), font=small)
    for c, pair in enumerate(pairs):
        d.text((150 + c * 80 + 22, 52), f"{pair:02d}", fill=(0, 0, 0),
               font=small)
    for pi in range(35):
        yy = 70 + pi * 80
        d.text((8, yy + 28), ("UNSEEN " if pi >= 30 else "") + f"SYN{pi + 1:03d}",
               fill=(18, 53, 91), font=small)
        for c, pair in enumerate(pairs):
            i = np.where((p == pi) & (y == pair))[0][0]
            g.paste(glyph(i, 76), (150 + c * 80, yy))
    args.results_dir.mkdir(parents=True, exist_ok=True)
    g.save(args.results_dir / "q3_virtual_writer_gallery.png")
    print("gallery done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
