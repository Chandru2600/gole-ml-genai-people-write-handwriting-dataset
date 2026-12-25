"""Q3 synthetic handwriting-STYLE dataset generation (no training).

30 synthetic style profiles SYN001..SYN030 x 100 Gole pairs x 5 variations
= 15,000 samples. These are SYNTHETIC style profiles produced by image
transforms of glyphs rendered with the official GoleStandard PUA font
(npm @esetu-solutions/gole-number-system-fonts v1.0.2, unmodified,
chr(0xE441+pair)). They are NOT human volunteers and must never be
described as such; genuine volunteer collection has not happened.

Per profile (consistent, reproducible): slant, stroke thickness
(dilate/erode), scale x/y, rotation, elastic deformation strength, ink
intensity, baseline shift, ink-gap probability, edge roughness (noise).
Per sample: small jitter around the profile values + a fresh elastic
field seeded per profile+pair+variation (+attempt on QC retry).

Split by profile (writer-independent style split):
  profiles 0-20 train, 21-24 validation, 25-29 test.

Outputs:
  data/handwriting_style_configs.json
  data/handwriting_synth.npz   X float32 (N,32,32,1) ink=1, y pair, profile idx
  data/handwriting_synth.csv   sample_id,profile,pair,main,modifier,split
  results/handwriting_dataset_stats.json
  results/handwriting_contact_sheet.png
  results/handwriting_class_distribution.png
Deterministic seed 20261225.

Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling scripts
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import normalise_glyph, SEED  # noqa: E402
# labels.py is not part of this repo; resolve the font locally.
def _resolve_pua_ttf():
    """Locate the official GoleStandard PUA font (unmodified).

    Search order: $GOLE_PUA_TTF, then <repo>/node_modules (created by
    `npm install @gole-number-system/gole-core`, which depends on
    @esetu-solutions/gole-number-system-fonts), then a fonts checkout
    from scripts/download_fonts.py, then ./node/node_modules.
    The font file itself is never bundled in this repository.
    """
    env = os.environ.get("GOLE_PUA_TTF")
    if env:
        return env
    here = Path(__file__).resolve().parent
    rels = [
        os.path.join("node_modules", "@esetu-solutions",
                     "gole-number-system-fonts", "fonts", "PUA",
                     "GoleStandard_PUA.ttf"),
        os.path.join("gole-number-system-fonts", "fonts", "PUA",
                     "GoleStandard_PUA.ttf"),
        os.path.join("node", "node_modules", "@esetu-solutions",
                     "gole-number-system-fonts", "fonts", "PUA",
                     "GoleStandard_PUA.ttf"),
    ]
    candidates = [str(Path(base) / rel)
                  for base in (here.parent, here, Path.cwd())
                  for rel in rels]
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return candidates[0]  # default; error at use site names this path


GOLE_PUA_TTF = _resolve_pua_ttf()

ROOT = Path(__file__).resolve().parents[1]  # repo root

# Expected repo layout (all paths below are repo-relative):
#   data/kaggle/{metadata.csv,labels.csv,images/...}  Kaggle dataset
#       (scripts/download_dataset.py; not redistributed, see README)
#   data/*.npz, data/labels_train/, data/labels_eval/  generated data
#   models/   trained model files (added by the coordinator / training)
#   results/  metrics JSON + plots written by the training/eval scripts
#   node_modules/  from `npm install @gole-number-system/gole-core`
#       (bundles the official GoleStandard fonts; or set $GOLE_PUA_TTF)
DATA = ROOT / "data"
RESULTS = ROOT / "results"

N_PROFILES = 30
N_PAIRS = 100
N_VAR = 5
CANVAS = 224          # transform canvas; base glyph rendered at ~160px
GLYPH = 160
INK_MIN, INK_MAX = 0.02, 0.45
MAX_ATTEMPTS = 50

# precomputed coordinate grids for elastic remap (float32, shared)
_YY, _XX = np.mgrid[0:CANVAS, 0:CANVAS].astype(np.float32)


def split_of(profile_idx):
    if profile_idx <= 20:
        return "train"
    if profile_idx <= 24:
        return "validation"
    return "test"


def make_profiles():
    """30 consistent synthetic style configs, deterministic from SEED."""
    rng = np.random.default_rng(SEED)
    profiles = []
    for i in range(N_PROFILES):
        thickness = int(rng.integers(-2, 4))  # -2..+3 morphology steps
        profiles.append({
            "profile_id": f"SYN{i + 1:03d}",
            "profile_index": i,
            "synthetic": True,
            "slant": round(float(rng.uniform(-0.25, 0.25)), 4),
            "stroke_thickness_delta": thickness,
            "stroke_operation": ("dilate_ink" if thickness > 0 else
                                 "erode_ink" if thickness < 0 else "none"),
            "stroke_kernel_size": 3,
            "scale_x": round(float(rng.uniform(0.85, 1.15)), 4),
            "scale_y": round(float(rng.uniform(0.85, 1.15)), 4),
            "rotation_deg": round(float(rng.uniform(-8.0, 8.0)), 3),
            "elastic_strength_px": round(float(rng.uniform(2.0, 9.0)), 3),
            "elastic_grid": int(rng.integers(6, 13)),  # smoothing scale
            "ink_intensity": round(float(rng.uniform(0.55, 1.0)), 4),
            "baseline_shift_px": round(float(rng.uniform(-10.0, 10.0)), 3),
            "ink_gap_probability": round(float(rng.uniform(0.0, 0.35)), 4),
            "edge_roughness_sigma": round(float(rng.uniform(0.0, 12.0)), 3),
        })
    return profiles


def render_base_glyphs():
    """Pre-render the 100 base glyphs once from the official PUA font."""
    font = ImageFont.truetype(GOLE_PUA_TTF, int(GLYPH * 0.92))
    bases = []
    for pair in range(N_PAIRS):
        ch = chr(0xE441 + pair)
        img = Image.new("L", (CANVAS, CANVAS), 255)
        d = ImageDraw.Draw(img)
        bbox = d.textbbox((0, 0), ch, font=font)
        d.text(((CANVAS - (bbox[2] - bbox[0])) / 2 - bbox[0],
                (CANVAS - (bbox[3] - bbox[1])) / 2 - bbox[1]),
               ch, font=font, fill=0)
        bases.append(np.asarray(img, dtype=np.uint8))
    return bases


def transform(base, cfg, rng):
    """Apply one profile's handwriting-style transforms to a base glyph."""
    # small per-variation jitter around the consistent profile values
    slant = cfg["slant"] + rng.uniform(-0.03, 0.03)
    sx = cfg["scale_x"] * rng.uniform(0.97, 1.03)
    sy = cfg["scale_y"] * rng.uniform(0.97, 1.03)
    rot = np.deg2rad(cfg["rotation_deg"] + rng.uniform(-2.0, 2.0))
    baseline = cfg["baseline_shift_px"] + rng.uniform(-4.0, 4.0)
    dx = rng.uniform(-4.0, 4.0)

    # single affine: scale -> slant (x shear by y) -> rotate -> translate,
    # all about the canvas centre
    c = CANVAS / 2.0
    cosr, sinr = np.cos(rot), np.sin(rot)
    # M = R @ Shear @ Scale
    a00 = cosr * sx
    a01 = cosr * slant * sy - sinr * sy
    a10 = sinr * sx
    a11 = sinr * slant * sy + cosr * sy
    M = np.array([[a00, a01, c + dx - (a00 * c + a01 * c)],
                  [a10, a11, c + baseline - (a10 * c + a11 * c)]],
                 dtype=np.float32)
    img = cv2.warpAffine(base, M, (CANVAS, CANVAS),
                         flags=cv2.INTER_LINEAR, borderValue=255)

    # elastic deformation: smoothed random displacement field
    strength = cfg["elastic_strength_px"] * rng.uniform(0.8, 1.2)
    if strength > 0.1:
        g = cfg["elastic_grid"]
        field = rng.standard_normal((2, g, g)).astype(np.float32)
        disp = np.empty((2, CANVAS, CANVAS), np.float32)
        for k in range(2):
            small = cv2.resize(field[k], (CANVAS, CANVAS),
                               interpolation=cv2.INTER_CUBIC)
            small = cv2.GaussianBlur(small, (0, 0), sigmaX=CANVAS / g / 2)
            m = np.abs(small).max()
            disp[k] = small / m * strength if m > 0 else small
        img = cv2.remap(img, _XX + disp[0], _YY + disp[1],
                        cv2.INTER_LINEAR, borderValue=255)

    # stroke thickness via morphology (ink is dark: dilating ink = eroding
    # the grayscale image, eroding ink = dilating it)
    t = cfg["stroke_thickness_delta"]
    if t != 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg["stroke_kernel_size"],) * 2)
        if t > 0:
            img = cv2.erode(img, kernel, iterations=t)
        else:
            img = cv2.dilate(img, kernel, iterations=-t)

    # ink gaps: sparing small white strokes/rectangles (pen lifts)
    if rng.random() < cfg["ink_gap_probability"]:
        for _ in range(int(rng.integers(1, 4))):
            x, y = int(rng.integers(30, CANVAS - 30)), int(
                rng.integers(30, CANVAS - 30))
            length = int(rng.integers(8, 31))
            ang = rng.uniform(0, np.pi)
            x2 = int(x + length * np.cos(ang))
            y2 = int(y + length * np.sin(ang))
            if rng.random() < 0.5:
                cv2.line(img, (x, y), (x2, y2), 255,
                         int(rng.integers(2, 6)))
            else:
                cv2.rectangle(img, (x, y),
                              (x + int(rng.integers(4, 16)),
                               y + int(rng.integers(2, 7))), 255, -1)

    # ink intensity + edge roughness noise
    a = img.astype(np.float32)
    a = 255.0 - (255.0 - a) * cfg["ink_intensity"]
    sigma = cfg["edge_roughness_sigma"]
    if sigma > 0.1:
        a += rng.standard_normal(a.shape, dtype=np.float32) * np.float32(sigma)
    return np.clip(a, 0, 255).astype(np.uint8)


def main(argv=None):
    global DATA, RESULTS, GOLE_PUA_TTF
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DATA,
                        help="output data directory (default: <repo>/data)")
    parser.add_argument("--results-dir", type=Path, default=RESULTS,
                        help="output results directory "
                             "(default: <repo>/results)")
    parser.add_argument("--font", default=None,
                        help="path to GoleStandard_PUA.ttf "
                             "(default: $GOLE_PUA_TTF or node_modules/...)")
    args = parser.parse_args(argv)
    DATA, RESULTS = args.data_dir, args.results_dir
    if args.font:
        GOLE_PUA_TTF = args.font
    if not os.path.isfile(GOLE_PUA_TTF):
        print(f"Official GoleStandard PUA font not found: {GOLE_PUA_TTF}",
              file=sys.stderr)
        print("Setup: run `npm install @gole-number-system/gole-core` in "
              "the repository root (bundles the fonts package), or "
              "`python scripts/download_fonts.py`, or pass --font PATH / "
              "set GOLE_PUA_TTF. The font is not bundled in this repo.",
              file=sys.stderr)
        return 2
    t0 = time.time()
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    profiles = make_profiles()
    with open(os.path.join(DATA, "handwriting_style_configs.json"), "w") as f:
        json.dump({
            "description": ("30 SYNTHETIC handwriting-style profiles "
                            "(SYN001..SYN030) generated by image transforms "
                            "of official-font glyphs. NOT human volunteers; "
                            "no genuine volunteer data is included."),
            "seed": SEED,
            "font": ("@esetu-solutions/gole-number-system-fonts v1.0.2 "
                     "GoleStandard_PUA.ttf (unmodified), chr(0xE441+pair)"),
            "profiles": profiles,
        }, f, indent=2)
    print("profiles written", flush=True)

    bases = render_base_glyphs()
    print("base glyphs rendered: 100", flush=True)

    n_total = N_PROFILES * N_PAIRS * N_VAR
    X = np.empty((n_total, 32, 32, 1), dtype=np.float32)
    y = np.empty(n_total, dtype=np.int64)
    prof_idx = np.empty(n_total, dtype=np.int64)
    rows = []
    rejects = 0
    idx = 0
    for cfg in profiles:
        pi = cfg["profile_index"]
        for pair in range(N_PAIRS):
            for var in range(N_VAR):
                for attempt in range(MAX_ATTEMPTS):
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [SEED, pi, pair, var, attempt]))
                    glyph = normalise_glyph(
                        transform(bases[pair], cfg, rng))
                    ink_frac = float((glyph > 0.5).mean())
                    if INK_MIN <= ink_frac <= INK_MAX:
                        break
                    rejects += 1
                else:
                    raise RuntimeError(
                        f"QC failed {MAX_ATTEMPTS}x for {cfg['profile_id']} "
                        f"pair {pair:02d} var {var} (ink {ink_frac:.3f})")
                X[idx, :, :, 0] = glyph
                y[idx] = pair
                prof_idx[idx] = pi
                rows.append({
                    "sample_id": f"{cfg['profile_id']}_p{pair:02d}_v{var}",
                    "profile": cfg["profile_id"],
                    "pair": f"{pair:02d}",
                    "main": pair // 10,
                    "modifier": pair % 10,
                    "split": split_of(pi),
                })
                idx += 1
        print(f"{cfg['profile_id']} done ({idx}/{n_total}) "
              f"rejects={rejects} elapsed={time.time() - t0:.1f}s",
              flush=True)

    np.savez_compressed(os.path.join(DATA, "handwriting_synth.npz"),
                        X=X, y=y, profile=prof_idx)
    with open(os.path.join(DATA, "handwriting_synth.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["sample_id", "profile", "pair", "main",
                           "modifier", "split"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved npz+csv: {n_total} samples", flush=True)

    # ---- stats ----
    ink_fracs = (X[:, :, :, 0] > 0.5).mean(axis=(1, 2)).astype(np.float32)
    splits = np.array([r["split"] for r in rows])
    stats = {
        "description": ("SYNTHETIC handwriting-style dataset (30 synthetic "
                        "style profiles SYN001..SYN030; NOT human "
                        "volunteers)."),
        "seed": SEED,
        "total_samples": int(n_total),
        "expected_samples": int(n_total),
        "qc_rejects_regenerated": int(rejects),
        "qc_ink_fraction_range": [INK_MIN, INK_MAX],
        "counts_per_split": {s: int((splits == s).sum())
                             for s in ("train", "validation", "test")},
        "counts_per_profile": {
            cfg["profile_id"]: int((prof_idx == cfg["profile_index"]).sum())
            for cfg in profiles},
        "counts_per_class": {f"{p:02d}": int((y == p).sum())
                             for p in range(N_PAIRS)},
        "ink_fraction": {
            "mean": float(ink_fracs.mean()),
            "std": float(ink_fracs.std()),
            "min": float(ink_fracs.min()),
            "max": float(ink_fracs.max()),
            "per_split_mean": {
                s: float(ink_fracs[splits == s].mean())
                for s in ("train", "validation", "test")},
        },
        "split_by_profile": {
            "train": [f"SYN{i + 1:03d}" for i in range(0, 21)],
            "validation": [f"SYN{i + 1:03d}" for i in range(21, 25)],
            "test": [f"SYN{i + 1:03d}" for i in range(25, 30)],
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(RESULTS, "handwriting_dataset_stats.json"),
              "w") as f:
        json.dump(stats, f, indent=2)

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show_profiles = [0, 3, 6, 9, 12, 15, 18, 21, 24, 29]
    show_pairs = [0, 11, 23, 37, 42, 55, 68, 74, 86, 99]
    fig, axes = plt.subplots(10, 10, figsize=(11, 11))
    for r, pi in enumerate(show_profiles):
        for c, pair in enumerate(show_pairs):
            i = ((pi * N_PAIRS) + pair) * N_VAR  # variation 0
            ax = axes[r][c]
            ax.imshow(1.0 - X[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{pair:02d}", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"SYN{pi + 1:03d}", fontsize=10)
    fig.suptitle("SYNTHETIC handwriting-style samples (synthetic style "
                 "profiles, NOT human volunteers)\nrows = synthetic profile, "
                 "columns = Gole pair", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(RESULTS, "handwriting_contact_sheet.png"),
                dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 4.5))
    bottom = np.zeros(N_PAIRS)
    for s, colour in (("train", "#3b6ea5"), ("validation", "#e0a458"),
                      ("test", "#7aa95c")):
        counts = np.array([int(((y == p) & (splits == s)).sum())
                           for p in range(N_PAIRS)], dtype=float)
        ax.bar(range(N_PAIRS), counts, bottom=bottom, label=s,
               color=colour, width=0.9)
        bottom += counts
    ax.set_xlabel("Gole pair class (00-99)")
    ax.set_ylabel("samples")
    ax.set_title("SYNTHETIC handwriting-style dataset: samples per class "
                 f"(total {n_total}, split by synthetic profile)")
    ax.set_xticks(range(0, 100, 5))
    ax.set_xticklabels([f"{p:02d}" for p in range(0, 100, 5)])
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS,
                             "handwriting_class_distribution.png"), dpi=130)
    plt.close(fig)

    runtime = time.time() - t0
    print(f"DONE total={n_total} rejects={rejects} "
          f"counts_per_split={stats['counts_per_split']} "
          f"ink_mean={stats['ink_fraction']['mean']:.4f} "
          f"runtime={runtime:.1f}s", flush=True)

    print("dataset written under data/; stats under results/")


if __name__ == "__main__":
    sys.exit(main())
