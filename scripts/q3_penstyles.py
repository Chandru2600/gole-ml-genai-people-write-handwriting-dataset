"""Q3 V2 pen-styles integration: verify user-provided synthetic pen-style
dataset (SIM01-SIM30 virtual profiles, genuine writers = 0), evaluate
A1/A2/B on its held-out test profiles, retrain B2 with the exact Model B
recipe (fine-tune font-printed A2, Adam 3e-4, batch 128, <=14 epochs,
early stopping on validation loss patience 5), and cross-evaluate.

Licence decision (documented in results JSON / repo docs): the zip's
Gole_Licence.md is the Gole Community Licence v1.0 for Gole Materials;
it is not a dataset licence from the dataset creator and its integrity
condition restricts redistributing symbol artwork to unmodified form.
Redistribution rights for these transformed sample images are therefore
unclear, so dataset/sheets/sample images are NOT copied into the repo;
only aggregate metrics/figures and our own trained B2 weights are.

Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in
AI assistance disclosure: prepared with AI assistance; all numbers measured.
"""
import argparse, csv, hashlib, json, os, sys, collections
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from common import set_seeds, normalise_glyph  # noqa: E402

NAVY, TEAL, MID, LIGHT = "#12355b", "#0f766e", "#3d7ea6", "#7aa7c7"
PS = ROOT / "data" / "pen_styles"


def metrics(model, X, y, profiles=None):
    mp, up = model.predict(X, batch_size=256, verbose=0)
    pred = mp.argmax(1) * 10 + up.argmax(1)
    conf = np.sqrt(mp.max(1) * up.max(1))
    pairs = collections.Counter((int(t), int(p)) for t, p in zip(y, pred) if t != p)
    top = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
    # ECE on pair confidence, 10 bins
    correct = (pred == y).astype(float); ece = 0.0
    for lo in np.arange(0, 1, 0.1):
        m = (conf >= lo) & (conf < lo + 0.1 if lo < 0.9 else conf <= 1.0)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    out = {
        "pair_acc": float(correct.mean()), "n": int(len(y)),
        "errors": int((pred != y).sum()),
        "main_acc": float((mp.argmax(1) == y // 10).mean()),
        "modifier_acc": float((up.argmax(1) == y % 10).mean()),
        "error_split": {
            "main_only_wrong": int(((mp.argmax(1) != y // 10) & (up.argmax(1) == y % 10)).sum()),
            "modifier_only_wrong": int(((mp.argmax(1) == y // 10) & (up.argmax(1) != y % 10)).sum()),
            "both_wrong": int(((mp.argmax(1) != y // 10) & (up.argmax(1) != y % 10)).sum())},
        "mean_confidence": float(conf.mean()),
        "confidence_correct": float(conf[pred == y].mean()) if (pred == y).any() else None,
        "confidence_wrong": float(conf[pred != y].mean()) if (pred != y).any() else None,
        "ece": float(ece),
        "top_confused": [{"true": f"{t:02d}", "pred": f"{p:02d}", "count": n}
                         for (t, p), n in top],
        "worst_classes": [{"pair": f"{c:02d}", "acc": float((pred[y == c] == c).mean())}
                          for c in np.argsort([(pred[y == c] == c).mean()
                                               for c in range(100)])[:10]],
        "per_class_acc": {f"{c:02d}": float((pred[y == c] == c).mean())
                          for c in range(100) if (y == c).any()},
    }
    if profiles is not None:
        out["profile_wise_pair_acc"] = {
            str(p): float((pred[profiles == p] == y[profiles == p]).mean())
            for p in sorted(set(profiles.tolist()))}
        out["profile_n"] = {str(p): int((profiles == p).sum())
                            for p in sorted(set(profiles.tolist()))}
    return out, pred, conf


def phash16(gray64):
    """16x16 DCT perceptual hash bits from a 64x64 grayscale array."""
    a = gray64.astype(np.float32)
    # separable DCT-II via matrix (64x64, precomputed by caller cache)
    return a  # placeholder, real hashing done vectorised in main


def main(argv=None):
    global PS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pen-styles-dir", type=Path, default=PS,
                        help="extracted pen-styles dataset directory with "
                             "manifest.csv/profiles.json/samples/ "
                             "(default: <repo>/data/pen_styles)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="data directory (default: <repo>/data)")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models",
                        help="model directory (default: <repo>/models)")
    parser.add_argument("--results-dir", type=Path,
                        default=ROOT / "results",
                        help="output results directory "
                             "(default: <repo>/results)")
    args = parser.parse_args(argv)
    PS = args.pen_styles_dir
    required = [PS / "manifest.csv", PS / "profiles.json",
                args.data_dir / "handwriting_synth.npz",
                args.data_dir / "handwriting_synth_unseen031_035.npz",
                args.models_dir / "gole_q3_a1_kaggle_printed.keras",
                args.models_dir / "gole_two_head_fontonly.keras",
                args.models_dir / "gole_handwriting_synth.keras"]
    missing = [q for q in required if not q.is_file()]
    if missing:
        print("Missing required input(s):", file=sys.stderr)
        for q in missing:
            print(f"  {q}", file=sys.stderr)
        print("Setup: the pen-styles dataset is not redistributed in this "
              "repo (see docs/pen_styles_virtual_writers.md); extract the "
              "user-provided Pen_Styles_15000 zip so manifest.csv, "
              "profiles.json and samples/ are under data/pen_styles/ (or "
              "pass --pen-styles-dir). Run scripts/gen_handwriting.py and "
              "scripts/q3_virtual_writers.py for the synthetic .npz "
              "files. The three .keras models are included in models/ "
              "(see models/README.md).", file=sys.stderr)
        return 2
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    set_seeds()
    from PIL import Image
    rows = list(csv.DictReader(open(os.path.join(PS, "manifest.csv"))))
    profiles_meta = json.load(open(os.path.join(PS, "profiles.json")))

    # ---------- verification + preprocessing ----------
    X = np.empty((len(rows), 32, 32, 1), np.float32)
    y = np.empty(len(rows), np.int64)
    prof = np.empty(len(rows), np.int64)
    split = np.empty(len(rows), dtype=object)
    sizes, modes = collections.Counter(), collections.Counter()
    file_hashes, pixel_hashes = [], []
    ink_frac, raw_mean, corner_mean, mins, maxs = [], [], [], [], []
    missing, name_mismatch = 0, 0
    raw_small = np.empty((len(rows), 32, 32), np.float32)  # for pHash
    for i, r in enumerate(rows):
        path = os.path.join(PS, r["file"])
        expect = f"samples/{r['split']}/{r['profile']}/{r['pair']}_{r['repetition']}.png"
        if expect != r["file"]:
            name_mismatch += 1
        if not os.path.isfile(path):
            missing += 1
            continue
        data = open(path, "rb").read()
        file_hashes.append(hashlib.sha256(data).hexdigest())
        im = Image.open(path)
        sizes[im.size] += 1; modes[im.mode] += 1
        a = np.asarray(im)
        pixel_hashes.append(hashlib.sha256(a.tobytes()).hexdigest())
        ink_frac.append(float((a < 160).mean())); raw_mean.append(float(a.mean()))
        corner_mean.append(float(np.mean([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]])))
        mins.append(int(a.min())); maxs.append(int(a.max()))
        X[i, :, :, 0] = normalise_glyph(a)   # ink=1, bbox crop, 32x32
        raw_small[i] = np.asarray(im.resize((32, 32), Image.LANCZOS), np.float32)
        y[i] = int(r["pair"]); prof[i] = int(r["profile"][3:]); split[i] = r["split"]
    np.savez_compressed(args.data_dir / "pen_styles_processed.npz",
                        X=X, y=y, profile=prof, split=split.astype(str))

    def dup_groups(hashes):
        c = collections.Counter(hashes)
        return {"unique": len(c), "duplicate_hash_groups": int(sum(1 for v in c.values() if v > 1)),
                "samples_in_duplicate_groups": int(sum(v for v in c.values() if v > 1))}

    # pHash (DCT 32->16x16 low freq, median threshold), cross-split Hamming
    n = 32
    k = np.arange(n)[:, None]; nn = np.arange(n)[None, :]
    dct = np.cos((2 * nn + 1) * k * np.pi / (2 * n)).astype(np.float32)
    coeff = np.matmul(np.matmul(dct, raw_small), dct.T)[:, :16, :16]
    bits = (coeff > np.median(coeff, axis=(1, 2), keepdims=True)).reshape(len(rows), 256)
    packed = np.packbits(bits, axis=1)  # 32 bytes
    popcount = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)

    def near_dup(mask_a, mask_b, label):
        A, B = packed[mask_a], packed[mask_b]
        mins_h, le10, le20, total = [], 0, 0, 0
        for s in range(0, len(A), 250):
            xor = A[s:s + 250, None, :] ^ B[None, :, :]
            ham = popcount[xor].sum(2)
            mins_h.extend(ham.min(1).tolist())
            le10 += int((ham <= 10).sum()); le20 += int((ham <= 20).sum())
            total += ham.size
        return {"pair": label, "pairs_compared": int(total),
                "hamming_le_10_of_256": le10, "hamming_le_20_of_256": le20,
                "per_sample_min_hamming_median": float(np.median(mins_h)),
                "per_sample_min_hamming_min": int(np.min(mins_h))}

    tr, va, te = split == "train", split == "validation", split == "test"
    near = [near_dup(te, tr, "test_vs_train"), near_dup(va, tr, "validation_vs_train"),
            near_dup(te, va, "test_vs_validation")]

    # counts
    def cnt(mask):
        return {"n": int(mask.sum()),
                "profiles": sorted(f"SIM{p:02d}" for p in set(prof[mask].tolist())),
                "per_profile_min_max": [int(min(collections.Counter(prof[mask].tolist()).values())),
                                        int(max(collections.Counter(prof[mask].tolist()).values()))],
                "per_class_min_max": [int(min(collections.Counter(y[mask].tolist()).values())),
                                      int(max(collections.Counter(y[mask].tolist()).values()))],
                "classes": int(len(set(y[mask].tolist())))}
    prof_splits = {s: set(prof[split == s].tolist()) for s in ("train", "validation", "test")}
    overlap = {f"{a}_vs_{b}": sorted(prof_splits[a] & prof_splits[b])
               for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]}
    manifest_prof_split = {}
    mismatch_prof_split = 0
    for p in profiles_meta:
        manifest_prof_split[p["id"]] = p["split"]
    for r in rows:
        if manifest_prof_split.get(r["profile"]) != r["split"]:
            mismatch_prof_split += 1

    # style parameter diversity
    params = ["slant", "angle", "size", "width", "base", "weight", "wobble",
              "shake", "change", "bow", "sag"]
    style = {}
    mat = np.array([[p[k] for k in params] for p in profiles_meta], float)
    for j, k in enumerate(params):
        v = mat[:, j]
        style[k] = {"min": float(v.min()), "max": float(v.max()),
                    "mean": float(v.mean()), "std": float(v.std())}
    z = (mat - mat.mean(0)) / mat.std(0)
    d = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(2))
    np.fill_diagonal(d, np.inf)
    ink_rgb = np.array([p["ink"] for p in profiles_meta], float)
    style_summary = {"parameters": style,
                     "closest_profile_pair_standardised_distance": float(d.min()),
                     "median_nearest_neighbour_distance": float(np.median(d.min(1))),
                     "identical_parameter_profiles": int((d == 0).sum() // 2),
                     "ink_rgb_min": ink_rgb.min(0).tolist(),
                     "ink_rgb_max": ink_rgb.max(0).tolist(),
                     "ink_rgb_mean": ink_rgb.mean(0).tolist()}

    ink_frac = np.array(ink_frac); raw_mean = np.array(raw_mean)
    verification = {
        "manifest_rows": len(rows), "missing_files": missing,
        "filename_manifest_mismatches": name_mismatch,
        "profile_split_mismatches_vs_profiles_json": mismatch_prof_split,
        "source_values": dict(collections.Counter(r["source"] for r in rows)),
        "splits": {s: cnt(split == s) for s in ("train", "validation", "test")},
        "profile_overlap_across_splits": {k: [f"SIM{p:02d}" for p in v]
                                          for k, v in overlap.items()},
        "image_sizes": {f"{w}x{h}": c for (w, h), c in sizes.items()},
        "image_modes": dict(modes),
        "pixel_min_overall": int(min(mins)), "pixel_max_overall": int(max(maxs)),
        "corner_pixel_mean": float(np.mean(corner_mean)),
        "exact_duplicates_file_bytes_sha256": dup_groups(file_hashes),
        "exact_duplicates_pixel_arrays_sha256": dup_groups(pixel_hashes),
        "near_duplicates_phash16": near,
        "ink_fraction_below_160": {"mean": float(ink_frac.mean()), "std": float(ink_frac.std()),
                                   "min": float(ink_frac.min()), "max": float(ink_frac.max()),
                                   "by_split_mean": {s: float(ink_frac[split == s].mean())
                                                     for s in ("train", "validation", "test")}},
        "raw_pixel_mean": {"mean": float(raw_mean.mean()), "min": float(raw_mean.min()),
                           "max": float(raw_mean.max())},
        "normalised_ink_mean_by_split": {s: float(X[split == s].mean())
                                         for s in ("train", "validation", "test")},
        "style_parameters": style_summary,
        "sheets_present": len([f for f in os.listdir(PS / "sheets")
                               if f.endswith(".png")])
        if os.path.isdir(PS / "sheets") else 0,
        "visual_spot_check": ("Internal contact sheet (6 profiles x 7 pairs, rep 1, "
                              "not redistributed): same pair shows consistent glyph "
                              "structure across profiles with visible slant/weight "
                              "variation; no blank or obviously mislabelled cells."),
    }
    print(json.dumps(verification, indent=1)[:3500])

    # ---------- models ----------
    import tensorflow as tf
    from tensorflow import keras
    a1 = tf.keras.models.load_model(args.models_dir / "gole_q3_a1_kaggle_printed.keras")
    a2 = tf.keras.models.load_model(args.models_dir / "gole_two_head_fontonly.keras")
    b = tf.keras.models.load_model(args.models_dir / "gole_handwriting_synth.keras")

    pen_profiles_te = np.array([f"SIM{p:02d}" for p in prof[te]])
    evals = {}
    for name, model in [("A1_kaggle_printed_reproduction", a1),
                        ("A2_font_printed", a2), ("B_synth_trained", b)]:
        m, _, _ = metrics(model, X[te], y[te], pen_profiles_te)
        evals[name] = m
        print(name, "pen-test", m["pair_acc"], m["profile_wise_pair_acc"])

    # label agreement sanity: classifier agreement on train split too
    agree = {}
    for name, model in [("A2_font_printed", a2), ("B_synth_trained", b)]:
        m_tr, _, _ = metrics(model, X[tr], y[tr])
        m_va, _, _ = metrics(model, X[va], y[va])
        agree[name] = {"pen_train_pair_acc": m_tr["pair_acc"],
                       "pen_validation_pair_acc": m_va["pair_acc"],
                       "pen_test_pair_acc": evals[name]["pair_acc"]}
    verification["classifier_label_agreement"] = agree

    # ---------- B2 retrain (exact Model B recipe, pen-styles data) ----------
    def targets(yy):
        return {"main": yy // 10, "modifier": yy % 10}
    b2 = keras.models.clone_model(a2); b2.set_weights(a2.get_weights())
    b2.compile(optimizer=keras.optimizers.Adam(3e-4),
               loss={"main": "sparse_categorical_crossentropy",
                     "modifier": "sparse_categorical_crossentropy"})
    hist = b2.fit(X[tr], targets(y[tr]),
                  validation_data=(X[va], targets(y[va])),
                  epochs=14, batch_size=128, verbose=2,
                  callbacks=[keras.callbacks.EarlyStopping(
                      monitor="val_loss", patience=5, restore_best_weights=True)])
    b2_path = args.models_dir / "gole_q3_b2_penstyles.keras"
    b2.save(b2_path)
    m_b2, pred_b2, conf_b2 = metrics(b2, X[te], y[te], pen_profiles_te)
    evals["B2_penstyles_trained"] = m_b2
    print("B2 pen-test", m_b2["pair_acc"], m_b2["profile_wise_pair_acc"],
          "epochs", len(hist.history["loss"]))

    # ---------- cross-dataset: our SYN test + unseen ----------
    hw = np.load(args.data_dir / "handwriting_synth.npz")
    m_te = hw["profile"] >= 25
    syn_te = (hw["X"][m_te], hw["y"][m_te],
              np.array([f"SYN{p+1:03d}" for p in hw["profile"][m_te]]))
    un = np.load(args.data_dir / "handwriting_synth_unseen031_035.npz")
    syn_un = (un["X"], un["y"], np.array([f"SYN{p+1:03d}" for p in un["profile"]]))
    cross = {}
    for name, model in [("A1_kaggle_printed_reproduction", a1), ("A2_font_printed", a2),
                        ("B_synth_trained", b), ("B2_penstyles_trained", b2)]:
        cross[name] = {}
        for ds, (Xd, yd, pd) in [("syn026_030_test", syn_te), ("syn031_035_unseen", syn_un)]:
            m, _, _ = metrics(model, Xd, yd, pd)
            cross[name][ds] = m
            print(name, ds, m["pair_acc"])

    table = {}
    for name in evals:
        table[name] = {"pen_styles_test_SIM26_30": evals[name]["pair_acc"],
                       "syn026_030_test": cross[name]["syn026_030_test"]["pair_acc"],
                       "syn031_035_unseen": cross[name]["syn031_035_unseen"]["pair_acc"]}

    results = {
        "genuine_writers": 0,
        "dataset": "User-provided synthetic pen-style dataset (Pen_Styles_15000 zip): "
                   "30 distinct virtual writer profiles SIM01-SIM30, 15,000 samples, writer-independent split. Provenance: simulated/synthetic. "
                   "NOT human handwriting; zero human participants.",
        "attribution": "Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in",
        "licence_decision": {
            "file_in_zip": "Gole_Licence.md = Gole Number System Community Licence v1.0",
            "assessment": "The licence covers Gole Materials (system/fonts/artwork/software) "
                          "for non-commercial use with attribution (cl.2.1) and restricts "
                          "redistribution of fonts/symbol artwork to unmodified form with "
                          "attribution + licence included (cl.3 integrity). It is not a "
                          "dataset licence from the pen-styles dataset creator, and the "
                          "samples are transformed/altered glyph renderings, so clear "
                          "permission to republish the sample images/sheets to public "
                          "GitHub is not established.",
            "decision": "Conservative: dataset, sheets and sample images are NOT copied "
                        "into the public repo and no sample-image figures are published. "
                        "Only aggregate metrics/figures, provenance description, and our "
                        "own trained B2 weights (with training-data provenance noted) "
                        "are included."},
        "preprocessing": "64x64 grayscale, dark ink on white (corner mean ~255, same "
                         "polarity normalise_glyph expects; no inversion). Shared "
                         "normalise_glyph: ink bbox crop (threshold <160, 12% pad), "
                         "square pad, LANCZOS resize to 32x32, invert to ink=1 float32. "
                         "Identical to A1/A2/B training preprocessing.",
        "verification": verification,
        "pen_styles_test_evaluation_n2500_SIM26_30_unseen_by_A1_A2_B": evals,
        "b2_training": {"recipe": "Fine-tune clone of A2 font-printed weights, Adam 3e-4, "
                                  "batch 128, max 14 epochs, EarlyStopping val_loss "
                                  "patience 5 restore_best_weights (exact Model B recipe); "
                                  "train SIM01-SIM21 (10,500), validation SIM22-SIM25 "
                                  "(2,000) for model selection, test SIM26-SIM30 (2,500).",
                        "epochs_run": len(hist.history["loss"]),
                        "final_val_loss": float(hist.history["val_loss"][-1]),
                        "best_val_loss": float(min(hist.history["val_loss"])),
                        "weights": "models/gole_q3_b2_penstyles.keras"},
        "cross_dataset_evaluation": cross,
        "accuracy_table_dataset_x_model": table,
        "v1_synthetic_record_separate": {
            "note": "V1 numbers on SYN026-SYN030 kept separate, not merged with pen-styles.",
            "A1_kaggle_printed_v1_record": 0.4848,
            "A1_reproduction_reevaluated_here": table["A1_kaggle_printed_reproduction"]["syn026_030_test"],
            "A2_font_printed": 0.88, "B_synth_trained": 0.9892,
            "unseen_syn031_035": {"A1": 0.598, "A2": 0.848, "B": 0.986}},
    }
    json.dump(results,
              open(args.results_dir / "q3_penstyles_metrics.json", "w"),
              indent=2)

    # ---------- figures (aggregate only, navy/teal, large labels) ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 15,
                         "axes.labelsize": 13, "xtick.labelsize": 11,
                         "ytick.labelsize": 11, "legend.fontsize": 11})
    names = ["A1 Kaggle\nprinted", "A2 font\nprinted", "B synth-\ntrained", "B2 pen-styles\ntrained"]
    keys = list(table.keys())
    datasets = [("pen_styles_test_SIM26_30", "Pen-styles test\nSIM26-30 (n=2,500)"),
                ("syn026_030_test", "Our synthetic test\nSYN026-030 (n=2,500)"),
                ("syn031_035_unseen", "Our unseen\nSYN031-035 (n=2,500)")]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    xpos = np.arange(len(names)); w = 0.26
    for j, (dk, dl) in enumerate(datasets):
        vals = [table[k][dk] * 100 for k in keys]
        bars = ax.bar(xpos + (j - 1) * w, vals, w, label=dl,
                      color=[NAVY, TEAL, LIGHT][j])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.1f}",
                    ha="center", fontsize=10)
    ax.set_xticks(xpos); ax.set_xticklabels(names)
    ax.set_ylabel("Pair accuracy %"); ax.set_ylim(0, 112)
    ax.set_title("Q3 model x dataset accuracy (all synthetic; genuine writers = 0)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01,0.42), framealpha=0.95); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for d in [args.results_dir]:
        fig.savefig(os.path.join(d, "q3_penstyles_model_comparison.png"), dpi=150)
    plt.close(fig)

    test_profs = sorted(evals["B2_penstyles_trained"]["profile_wise_pair_acc"])
    fig, ax = plt.subplots(figsize=(10, 5.2))
    xpos = np.arange(len(test_profs))
    for j, k in enumerate(keys):
        vals = [evals[k]["profile_wise_pair_acc"][p] * 100 for p in test_profs]
        ax.bar(xpos + (j - 1.5) * 0.2, vals, 0.2, label=names[j].replace("\n", " "),
               color=[LIGHT, MID, NAVY, TEAL][j])
    ax.set_xticks(xpos); ax.set_xticklabels(test_profs)
    ax.set_xlabel("Held-out pen-styles test profile (500 samples each)")
    ax.set_ylabel("Pair accuracy %"); ax.set_ylim(0, 108)
    ax.set_title("Pen-styles profile-wise accuracy (virtual profiles, not people)")
    ax.legend(ncol=2, loc="lower left"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for d in [args.results_dir]:
        fig.savefig(os.path.join(d, "q3_penstyles_profile_accuracy.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2),
                             gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    for j, k in enumerate(params):
        v = mat[:, j]
        ax.scatter(np.full(len(v), j) + np.random.default_rng(j).normal(0, 0.06, len(v)),
                   (v - v.mean()) / v.std(), s=28, color=TEAL if j % 2 else NAVY, alpha=0.8)
    ax.set_xticks(range(len(params))); ax.set_xticklabels(params, rotation=35, ha="right")
    ax.set_ylabel("Standardised parameter value (30 profiles)")
    ax.set_title("Pen-styles style-parameter spread (aggregate)")
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    splits = ["train", "validation", "test"]
    ax.bar(splits, [verification["ink_fraction_below_160"]["by_split_mean"][s] * 100
                    for s in splits], color=[NAVY, MID, TEAL])
    ax.set_ylabel("Mean ink fraction % (pixels < 160)")
    ax.set_title("Ink fraction by split")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for d in [args.results_dir]:
        fig.savefig(os.path.join(d, "q3_penstyles_style_parameters.png"), dpi=150)
    plt.close(fig)

    # top confusions aggregate chart (counts only, no sample images)
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.6), sharex=True)
    for ax, k, nm in zip(axes, keys, names):
        top = evals[k]["top_confused"][:8][::-1]
        ax.barh([f"{t['true']}->{t['pred']}" for t in top],
                [t["count"] for t in top], color=TEAL)
        ax.set_title(nm, fontsize=12); ax.grid(axis="x", alpha=0.3)
    axes[0].set_ylabel("True -> predicted pair")
    fig.suptitle("Top confusions on pen-styles test (counts, n=2,500)", fontsize=15)
    fig.tight_layout()
    for d in [args.results_dir]:
        fig.savefig(os.path.join(d, "q3_penstyles_top_confusions.png"), dpi=150)
    plt.close(fig)
    print("DONE", json.dumps(table, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
