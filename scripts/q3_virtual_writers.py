"""Q3 V2 virtual writers: named synthetic style profiles + unseen profiles.

SYN001-SYN030 are the existing synthetic profiles (NOT human volunteers;
genuine writers = 0). This script (1) derives a recognisable style
descriptor per profile from its measured transform parameters, (2)
quantifies inter-profile diversity, (3) generates five completely unseen
virtual-writer profiles SYN031-SYN035 with explicit archetypes using the
same transform pipeline (gen_handwriting.transform) and QC, (4) evaluates
A1/A2/B on them, and (5) writes per-profile contact sheets + a combined
gallery. No human identities, consent, or signatures are simulated.

Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in
AI assistance disclosure: prepared with AI assistance; numbers measured.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling scripts
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from common import normalise_glyph  # noqa: E402
import gen_handwriting as gh  # noqa: E402

NAVY, TEAL = "#12355b", "#0f766e"

# Explicit archetypes for unseen profiles, parameters inside the V1 ranges
# (slant +-0.25, thickness -2..+3, scale 0.85-1.15, rotation +-8,
# elastic 2-9px, ink 0.55-1.0, baseline +-10, gaps 0-0.35, roughness 0-12).
UNSEEN = [
    {"profile_id": "SYN031", "archetype": "neat / careful",
     "slant": 0.02, "stroke_thickness_delta": 0, "scale_x": 1.0,
     "scale_y": 1.0, "rotation_deg": 0.5, "elastic_strength_px": 2.2,
     "elastic_grid": 8, "ink_intensity": 0.95, "baseline_shift_px": 0.0,
     "ink_gap_probability": 0.02, "edge_roughness_sigma": 1.5},
    {"profile_id": "SYN032", "archetype": "fast, right-slant, thin pen",
     "slant": 0.24, "stroke_thickness_delta": -2, "scale_x": 0.88,
     "scale_y": 1.05, "rotation_deg": 3.0, "elastic_strength_px": 6.5,
     "elastic_grid": 7, "ink_intensity": 0.7, "baseline_shift_px": -4.0,
     "ink_gap_probability": 0.25, "edge_roughness_sigma": 5.0},
    {"profile_id": "SYN033", "archetype": "shaky, irregular curves",
     "slant": -0.05, "stroke_thickness_delta": 1, "scale_x": 1.05,
     "scale_y": 0.92, "rotation_deg": -4.0, "elastic_strength_px": 8.8,
     "elastic_grid": 6, "ink_intensity": 0.8, "baseline_shift_px": 6.0,
     "ink_gap_probability": 0.15, "edge_roughness_sigma": 9.0},
    {"profile_id": "SYN034", "archetype": "thick pen, heavy pressure",
     "slant": 0.08, "stroke_thickness_delta": 3, "scale_x": 1.12,
     "scale_y": 1.1, "rotation_deg": -2.0, "elastic_strength_px": 3.5,
     "elastic_grid": 10, "ink_intensity": 1.0, "baseline_shift_px": 2.0,
     "ink_gap_probability": 0.0, "edge_roughness_sigma": 3.0},
    {"profile_id": "SYN035",
     "archetype": "left-slant, disconnected strokes, uneven baseline",
     "slant": -0.23, "stroke_thickness_delta": -1, "scale_x": 0.9,
     "scale_y": 1.12, "rotation_deg": 6.0, "elastic_strength_px": 5.5,
     "elastic_grid": 9, "ink_intensity": 0.6, "baseline_shift_px": -9.0,
     "ink_gap_probability": 0.34, "edge_roughness_sigma": 11.0},
]


def descriptor(c):
    traits = []
    s = c["slant"]
    traits.append("strong right slant" if s > 0.15 else
                  "right slant" if s > 0.05 else
                  "strong left slant" if s < -0.15 else
                  "left slant" if s < -0.05 else "upright")
    t = c["stroke_thickness_delta"]
    traits.append("thick pen" if t >= 2 else "thin pen" if t <= -1
                  else "medium pen")
    e = c["elastic_strength_px"]
    traits.append("shaky/irregular curves" if e > 7 else
                  "rounded/loose curves" if e > 4.5 else "angular/steady")
    if c["ink_gap_probability"] > 0.22:
        traits.append("disconnected strokes")
    if c["edge_roughness_sigma"] > 8:
        traits.append("rough pen texture")
    if c["ink_intensity"] < 0.7:
        traits.append("light/inconsistent pressure")
    elif c["ink_intensity"] > 0.92:
        traits.append("heavy pressure")
    if abs(c["scale_x"] - c["scale_y"]) > 0.18:
        traits.append("uneven proportions")
    if abs(c["baseline_shift_px"]) > 7:
        traits.append("uneven baseline")
    if abs(c["rotation_deg"]) > 6:
        traits.append("tilted writing")
    return ", ".join(traits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="data directory (default: <repo>/data)")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models",
                        help="model directory (default: <repo>/models)")
    parser.add_argument("--results-dir", type=Path,
                        default=ROOT / "results",
                        help="output results directory "
                             "(default: <repo>/results)")
    args = parser.parse_args(argv)
    required = [args.data_dir / "handwriting_synth.npz",
                args.data_dir / "handwriting_style_configs.json",
                args.models_dir / "gole_q3_a1_kaggle_printed.keras",
                args.models_dir / "gole_two_head_fontonly.keras",
                args.models_dir / "gole_handwriting_synth.keras"]
    missing = [q for q in required if not q.is_file()]
    if not os.path.isfile(gh.GOLE_PUA_TTF):
        missing.append(Path(gh.GOLE_PUA_TTF))
    if missing:
        print("Missing required input(s):", file=sys.stderr)
        for q in missing:
            print(f"  {q}", file=sys.stderr)
        print("Setup: run `npm install @gole-number-system/gole-core` for "
              "the official font (or set GOLE_PUA_TTF), then "
              "`python scripts/gen_handwriting.py` for the synthetic "
              "dataset/configs. The three .keras models are included in "
              "models/ (see models/README.md).", file=sys.stderr)
        return 2
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hw = np.load(args.data_dir / "handwriting_synth.npz")
    X, y, prof = hw["X"], hw["y"], hw["profile"]
    cfg = json.load(open(
        args.data_dir / "handwriting_style_configs.json"))["profiles"]
    for i, c in enumerate(UNSEEN):
        c.update({"profile_index": 30 + i, "synthetic": True,
                  "stroke_operation": ("dilate_ink" if c["stroke_thickness_delta"] > 0
                                       else "erode_ink" if c["stroke_thickness_delta"] < 0
                                       else "none"),
                  "stroke_kernel_size": 3})
    all_cfg = cfg + UNSEEN

    # --- generate unseen SYN031-035 (100 pairs x 5 variations, same QC) ---
    bases = gh.render_base_glyphs()
    Xu = np.empty((2500, 32, 32, 1), np.float32)
    yu = np.empty(2500, np.int64); pu = np.empty(2500, np.int64)
    rejects = idx = 0
    for c in UNSEEN:
        pi = c["profile_index"]
        for pair in range(100):
            for var in range(5):
                for attempt in range(50):
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [20261226, pi, pair, var, attempt]))
                    g = normalise_glyph(gh.transform(bases[pair], c, rng))
                    ink = float((g > 0.5).mean())
                    if 0.02 <= ink <= 0.45:
                        break
                    rejects += 1
                Xu[idx, :, :, 0] = g; yu[idx] = pair; pu[idx] = pi; idx += 1
        print(c["profile_id"], c["archetype"], "done", flush=True)
    np.savez_compressed(args.data_dir / "handwriting_synth_unseen031_035.npz",
                        X=Xu, y=yu, profile=pu)
    json.dump({"description": "5 completely unseen SYNTHETIC virtual-writer "
               "profiles SYN031-SYN035 (NOT human volunteers; genuine "
               "writers 0), generated 2026-12-25 V2 with explicit archetypes "
               "via gen_handwriting.transform, seed 20261226.",
               "profiles": UNSEEN, "qc_rejects_regenerated": rejects},
              open(args.data_dir / "handwriting_unseen_configs.json", "w"),
              indent=2)

    # --- diversity quantification ---
    numkeys = ["slant", "stroke_thickness_delta", "scale_x", "scale_y",
               "rotation_deg", "elastic_strength_px", "ink_intensity",
               "baseline_shift_px", "ink_gap_probability",
               "edge_roughness_sigma"]
    spread = {}
    for k in numkeys:
        v30 = np.array([c[k] for c in cfg], float)
        v35 = np.array([c[k] for c in all_cfg], float)
        spread[k] = {"SYN001-030_min": float(v30.min()),
                     "SYN001-030_max": float(v30.max()),
                     "SYN001-030_std": float(v30.std()),
                     "SYN001-035_min": float(v35.min()),
                     "SYN001-035_max": float(v35.max())}
    # same-class cosine: within-profile vs across-profile (variation 0..4)
    rng = np.random.default_rng(7)
    F = X.reshape(15000, -1).astype(np.float32)
    F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-9
    within, across = [], []
    for _ in range(4000):
        pair = int(rng.integers(0, 100))
        p1, p2 = rng.choice(30, 2, replace=False)
        v1, v2, v3 = rng.choice(5, 3, replace=False)
        i1 = (p1 * 100 + pair) * 5 + v1
        within.append(float(F[i1] @ F[(p1 * 100 + pair) * 5 + v2]))
        across.append(float(F[i1] @ F[(p2 * 100 + pair) * 5 + v3]))
    # profile centroid distances (mean image per profile)
    cents = np.stack([X[prof == p].mean(axis=0).ravel() for p in range(30)])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9
    sim = cents @ cents.T
    iu = np.triu_indices(30, 1)
    diversity = {
        "parameter_spread": spread,
        "same_class_cosine_within_profile": {
            "mean": float(np.mean(within)), "std": float(np.std(within)),
            "n_pairs_sampled": len(within)},
        "same_class_cosine_across_profiles": {
            "mean": float(np.mean(across)), "std": float(np.std(across)),
            "n_pairs_sampled": len(across)},
        "profile_centroid_cosine": {
            "min": float(sim[iu].min()), "mean": float(sim[iu].mean()),
            "max": float(sim[iu].max()),
            "most_dissimilar_pair": [f"SYN{iu[0][sim[iu].argmin()] + 1:03d}",
                                     f"SYN{iu[1][sim[iu].argmin()] + 1:03d}"]},
        "interpretation": "Across-profile same-class similarity is "
            "materially lower than within-profile, i.e. profiles are "
            "recognisably different styles, not jitter around one style."}

    # --- evaluate A1/A2/B on unseen profiles ---
    import tensorflow as tf
    models = {"A1_kaggle_printed_only": "gole_q3_a1_kaggle_printed.keras",
              "A2_font_printed": "gole_two_head_fontonly.keras",
              "B_synthetic_handwriting_trained": "gole_handwriting_synth.keras"}
    unseen_eval = {}
    for mk, fn in models.items():
        m = tf.keras.models.load_model(args.models_dir / fn)
        mp, up = m.predict(Xu, batch_size=256, verbose=0)
        pred = mp.argmax(1) * 10 + up.argmax(1)
        conf = np.sqrt(mp.max(1) * up.max(1))
        from collections import Counter
        pairs = Counter((int(t), int(p)) for t, p in zip(yu, pred) if t != p)
        unseen_eval[mk] = {
            "n": 2500, "pair_acc": float((pred == yu).mean()),
            "main_acc": float((pred // 10 == yu // 10).mean()),
            "modifier_acc": float((pred % 10 == yu % 10).mean()),
            "errors": int((pred != yu).sum()),
            "mean_confidence": float(conf.mean()),
            "per_profile": {UNSEEN[i]["profile_id"]: {
                "archetype": UNSEEN[i]["archetype"],
                "pair_acc": float((pred[pu == 30 + i] == yu[pu == 30 + i]).mean()),
                "errors": int((pred[pu == 30 + i] != yu[pu == 30 + i]).sum())}
                for i in range(5)},
            "top_confused": [{"true": f"{t:02d}", "pred": f"{p:02d}",
                              "count": n} for (t, p), n in pairs.most_common(10)]}
        print(mk, unseen_eval[mk]["pair_acc"])

    ink_u = (Xu[..., 0] > 0.5).mean(axis=(1, 2))
    out = {
        "genuine_writers": 0,
        "note": "Virtual writers are synthetic style profiles, NOT human "
                "volunteers. No identities/consent/signatures simulated.",
        "profiles_SYN001_030": [
            {"profile_id": c["profile_id"], "style_descriptor": descriptor(c),
             "split": ("train" if c["profile_index"] <= 20 else
                       "validation" if c["profile_index"] <= 24 else "test"),
             "samples": 500, "classes": 100, "variations_per_class": 5}
            for c in cfg],
        "unseen_profiles_SYN031_035": [
            {"profile_id": c["profile_id"], "archetype": c["archetype"],
             "style_descriptor": descriptor(c), "samples": 500}
            for c in UNSEEN],
        "dataset": {"total_SYN001_030": 15000, "unseen_SYN031_035": 2500,
                    "qc_ink_range": [0.02, 0.45],
                    "unseen_qc_rejects_regenerated": rejects,
                    "unseen_ink_fraction_mean": float(ink_u.mean()),
                    "unseen_ink_fraction_min": float(ink_u.min()),
                    "unseen_ink_fraction_max": float(ink_u.max()),
                    "split": "train SYN001-021 / validation SYN022-025 / "
                             "test SYN026-030 / completely unseen "
                             "SYN031-035 (never used in training or "
                             "model selection)"},
        "diversity": diversity,
        "unseen_evaluation": unseen_eval,
        "retrain_decision": "Existing 15,000-sample dataset already spans "
            "the full parameter ranges with material inter-profile "
            "diversity (see diversity); regenerating it would break "
            "comparability with V1 A1/A2/B. Decision: keep SYN001-030 and "
            "model B unchanged, add SYN031-035 as a completely unseen "
            "generalisation test instead of retraining.",
        "runtime_seconds": round(time.time() - t0, 1)}
    json.dump(out,
              open(args.results_dir / "q3_virtual_writers.json", "w"),
              indent=2)

    # --- contact sheets + gallery ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11})
    Xall = np.concatenate([X, Xu]); yall = np.concatenate([y, yu])
    pall = np.concatenate([prof, pu])
    os.makedirs(args.results_dir / "virtual_writers", exist_ok=True)
    for c in all_cfg:
        pi = c["profile_index"]
        fig, axes = plt.subplots(10, 10, figsize=(10, 10.6))
        for pair in range(100):
            ax = axes[pair // 10, pair % 10]
            i = np.where((pall == pi) & (yall == pair))[0][0]
            ax.imshow(1 - Xall[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{pair:02d}", fontsize=8)
        fig.suptitle(f"{c['profile_id']} — virtual writer (synthetic, NOT a "
                     f"human volunteer)\n{descriptor(c)}",
                     color=NAVY, fontweight="bold", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        for d in [args.results_dir / "virtual_writers"]:
            fig.savefig(os.path.join(d, f"{c['profile_id']}_contact_sheet.png"),
                        dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    show_pairs = [1, 11, 26, 37, 44, 55, 68, 91]
    fig, axes = plt.subplots(35, len(show_pairs), figsize=(11, 30))
    for r, c in enumerate(all_cfg):
        pi = c["profile_index"]
        for col, pair in enumerate(show_pairs):
            ax = axes[r, col]
            i = np.where((pall == pi) & (yall == pair))[0][0]
            ax.imshow(1 - Xall[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"pair {pair:02d}", fontsize=11)
            if col == 0:
                tag = "UNSEEN " if pi >= 30 else ""
                ax.set_ylabel(f"{tag}{c['profile_id']}", fontsize=9,
                              rotation=0, ha="right", va="center")
    fig.suptitle("Virtual-writer gallery — 35 synthetic profiles "
                 "(SYN031-035 completely unseen)\nNOT human volunteers; "
                 "genuine writers = 0", color=NAVY, fontweight="bold",
                 fontsize=15)
    fig.tight_layout(rect=[0.06, 0, 1, 0.985])
    for d in [args.results_dir]:
        fig.savefig(os.path.join(d, "q3_virtual_writer_gallery.png"), dpi=130,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(json.dumps({k: v["pair_acc"] for k, v in unseen_eval.items()},
                     indent=2))
    print("diversity within/across", diversity["same_class_cosine_within_profile"],
          diversity["same_class_cosine_across_profiles"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
