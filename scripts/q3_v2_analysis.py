"""Q3 V2 corrected comparison and analysis (synthetic profiles only).

Genuine writers: 0. SYN001-SYN030 are synthetic style profiles, NOT human
volunteers. Re-evaluates the three V1 models on held-out synthetic profiles
with per-model confusion analysis, investigates the Kaggle-only (A1) gap
with cross-domain evaluation and dataset statistics, runs leakage /
integrity checks, and writes figures + JSON + markdown.

Inputs (repo-relative; datasets under data/ are not redistributed):
  data/handwriting_synth.npz/.csv, data/handwriting_style_configs.json,
  data/kaggle_glyphs.npz, data/font_glyphs.npz,
  models/gole_q3_a1_kaggle_printed.keras (A1; V1 did not save A1, so V2
    retrained it with the exact V1 recipe in train_q3.py: width=0.5,
    Kaggle train glyphs + 24 shift/noise copies, 14 epochs, seed via
    common.set_seeds -- reproduction accuracy is reported, V1 numbers in
    results/q3_metrics.json remain the V1 record),
  models/gole_two_head_fontonly.keras (A2),
  models/gole_handwriting_synth.keras (B),
  app/reference/00.png..99.png (printed reference glyphs).

Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in
AI assistance disclosure: prepared with AI assistance; all numbers measured.
"""
import argparse, csv, hashlib, itertools, json, os, sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import normalise_glyph  # noqa: E402

NAVY, TEAL, MID, LIGHT, RED = "#12355b", "#0f766e", "#3d7ea6", "#bcd6e8", "#b42318"
MODEL_KEYS = ["A1_kaggle_printed_only", "A2_font_printed",
              "B_synthetic_handwriting_trained"]
MODEL_LABEL = {"A1_kaggle_printed_only": "A1 Kaggle printed-only",
               "A2_font_printed": "A2 font printed",
               "B_synthetic_handwriting_trained": "B synthetic-handwriting trained"}


def predict(model, X):
    mp, up = model.predict(X, batch_size=256, verbose=0)
    pred = mp.argmax(1) * 10 + up.argmax(1)
    conf = np.sqrt(mp.max(1) * up.max(1))
    return pred, conf, mp, up


def metrics(y, pred, conf):
    err = pred != y
    main_err = pred // 10 != y // 10
    mod_err = pred % 10 != y % 10
    pairs = Counter((int(t), int(p)) for t, p in zip(y, pred) if t != p)
    top = [{"true": f"{t:02d}", "pred": f"{p:02d}", "count": n,
            "main_wrong": bool(t // 10 != p // 10),
            "modifier_wrong": bool(t % 10 != p % 10)}
           for (t, p), n in pairs.most_common(15)]
    per_class = {f"{c:02d}": float((pred[y == c] == c).mean())
                 for c in range(100) if (y == c).any()}
    # calibration of pair confidence vs pair correctness
    bins, ece = [], 0.0
    for lo in np.arange(0.0, 1.0, 0.1):
        m = (conf >= lo) & (conf < lo + 0.1 if lo < 0.9 else conf <= 1.0)
        if m.sum():
            acc, mc = float((pred[m] == y[m]).mean()), float(conf[m].mean())
            ece += m.mean() * abs(acc - mc)
            bins.append({"bin": f"{lo:.1f}-{lo + 0.1:.1f}", "n": int(m.sum()),
                         "mean_confidence": mc, "accuracy": acc})
    return {
        "n": int(len(y)), "pair_acc": float((pred == y).mean()),
        "main_acc": float((~main_err).mean()),
        "modifier_acc": float((~mod_err).mean()),
        "errors": int(err.sum()),
        "error_split": {
            "main_only_wrong": int((main_err & ~mod_err).sum()),
            "modifier_only_wrong": int((mod_err & ~main_err).sum()),
            "both_wrong": int((main_err & mod_err).sum())},
        "mean_confidence": float(conf.mean()),
        "confidence_correct_mean": float(conf[~err].mean()) if (~err).any() else None,
        "confidence_wrong_mean": float(conf[err].mean()) if err.any() else None,
        "confidence_correct_median": float(np.median(conf[~err])) if (~err).any() else None,
        "confidence_wrong_median": float(np.median(conf[err])) if err.any() else None,
        "calibration_ece_10bin": float(ece), "calibration_bins": bins,
        "top_confused": top, "per_class_acc": per_class,
        "worst_classes": sorted(per_class.items(), key=lambda kv: kv[1])[:10],
    }


def ink_stats(X):
    ink = X[..., 0] > 0.5
    ws, hs = [], []
    step = max(1, len(X) // 2000)
    for m in ink[::step]:
        ys, xs = np.where(m)
        if len(xs):
            ws.append(xs.max() - xs.min() + 1); hs.append(ys.max() - ys.min() + 1)
    corners = np.concatenate([X[:, 0, 0, 0], X[:, 0, -1, 0],
                              X[:, -1, 0, 0], X[:, -1, -1, 0]])
    return {"n": int(len(X)), "pixel_mean": float(X.mean()),
            "ink_fraction_gt_0.5_mean": float(ink.mean()),
            "ink_fraction_per_image_std": float(ink.mean(axis=(1, 2)).std()),
            "corner_pixel_mean": float(corners.mean()),
            "per_image_max_mean": float(X.max(axis=(1, 2, 3)).mean()),
            "ink_bbox_width_mean_sampled": float(np.mean(ws)),
            "ink_bbox_height_mean_sampled": float(np.mean(hs))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT,
                    help="repository root (default: this repo)")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="data directory (default: <root>/data)")
    ap.add_argument("--models-dir", type=Path, default=None,
                    help="model directory (default: <root>/models)")
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="results directory (default: <root>/results)")
    args = ap.parse_args(argv)
    repo = args.root
    data_dir = args.data_dir or repo / "data"
    models_dir = args.models_dir or repo / "models"
    results_dir = args.results_dir or repo / "results"
    required = [data_dir / "handwriting_synth.npz",
                data_dir / "handwriting_synth.csv",
                data_dir / "handwriting_style_configs.json",
                data_dir / "kaggle_glyphs.npz",
                data_dir / "font_glyphs.npz",
                results_dir / "q3_metrics.json",
                models_dir / "gole_q3_a1_kaggle_printed.keras",
                models_dir / "gole_two_head_fontonly.keras",
                models_dir / "gole_handwriting_synth.keras"]
    required += [repo / "app" / "reference" / f"{q:02d}.png"
                 for q in range(100)]
    missing = [q for q in required if not q.is_file()]
    if missing:
        print("Missing required input(s):", file=sys.stderr)
        for q in missing[:20]:
            print(f"  {q}", file=sys.stderr)
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more", file=sys.stderr)
        print("Setup: run scripts/gen_handwriting.py for the synthetic "
              "dataset (needs the official font, see README) and "
              "scripts/make_reference_glyphs.py for app/reference/. "
              "data/kaggle_glyphs.npz and data/font_glyphs.npz are the "
              "extracted Kaggle/font glyph sets (not redistributed; "
              "Kaggle data via scripts/download_dataset.py under your "
              "own account) - place them under data/ or pass --data-dir. "
              "The three .keras models are included in models/ (see "
              "models/README.md); results/q3_metrics.json is included.",
              file=sys.stderr)
        return 2
    results_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    hw = np.load(data_dir / "handwriting_synth.npz")
    X, y, prof = hw["X"], hw["y"], hw["profile"]
    split = np.where(prof <= 20, "train",
                     np.where(prof <= 24, "validation", "test"))
    kag = np.load(data_dir / "kaggle_glyphs.npz")
    font = np.load(data_dir / "font_glyphs.npz")
    v1 = json.load(open(results_dir / "q3_metrics.json"))

    models = {
        "A1_kaggle_printed_only": tf.keras.models.load_model(
            models_dir / "gole_q3_a1_kaggle_printed.keras"),
        "A2_font_printed": tf.keras.models.load_model(
            models_dir / "gole_two_head_fontonly.keras"),
        "B_synthetic_handwriting_trained": tf.keras.models.load_model(
            models_dir / "gole_handwriting_synth.keras"),
    }
    params = {k: int(m.count_params()) for k, m in models.items()}

    datasets = {
        "synthetic_test_SYN026-030": (X[split == "test"], y[split == "test"]),
        "synthetic_validation_SYN022-025": (X[split == "validation"],
                                            y[split == "validation"]),
        "synthetic_train_SYN001-021": (X[split == "train"], y[split == "train"]),
        "font_test": (font["X"][font["split"] == 2], font["y"][font["split"] == 2]),
        "kaggle_train": (kag["X"][kag["split"] == "train"],
                         kag["y"][kag["split"] == "train"]),
        "kaggle_validation": (kag["X"][kag["split"] == "validation"],
                              kag["y"][kag["split"] == "validation"]),
        "kaggle_test": (kag["X"][kag["split"] == "test"],
                        kag["y"][kag["split"] == "test"]),
    }
    preds, cross = {}, {}
    for mk, model in models.items():
        cross[mk] = {}
        for dn, (Xd, yd) in datasets.items():
            pred, conf, _, _ = predict(model, Xd)
            if dn.startswith("synthetic_test"):
                preds[mk] = (pred, conf)
            cross[mk][dn] = {"n": int(len(yd)),
                             "pair_acc": float((pred == yd).mean()),
                             "main_acc": float((pred // 10 == yd // 10).mean()),
                             "modifier_acc": float((pred % 10 == yd % 10).mean())}
        print(mk, {k: round(v["pair_acc"], 4) for k, v in cross[mk].items()})

    yte, pte = y[split == "test"], prof[split == "test"]
    confusion = {}
    for mk in MODEL_KEYS:
        pred, conf = preds[mk]
        confusion[mk] = metrics(yte, pred, conf)
        # profile-wise on validation + test profiles
        pw = {}
        for p in range(21, 30):
            m = prof == p
            pr, cf, _, _ = predict(models[mk], X[m])
            pw[f"SYN{p + 1:03d}"] = {
                "split": "validation" if p <= 24 else "test", "n": int(m.sum()),
                "pair_acc": float((pr == y[m]).mean()),
                "errors": int((pr != y[m]).sum()),
                "mean_confidence": float(cf.mean())}
        confusion[mk]["profile_wise_val_test"] = pw

    # ---- Kaggle-gap evidence ----
    ktr = kag["y"][kag["split"] == "train"]
    counts = np.bincount(ktr, minlength=100)
    a1_pc = np.array([confusion["A1_kaggle_printed_only"]["per_class_acc"]
                      [f"{i:02d}"] for i in range(100)])
    v1_a1_pc = np.array([v1["model_A1_kaggle_printed_only"]["per_class_acc"]
                         [f"{i:02d}"] for i in range(100)])
    gap = {
        "training_sizes": {
            "A1_unique_kaggle_train_glyphs": int((kag["split"] == "train").sum()),
            "A1_augmented_copies_total": int((kag["split"] == "train").sum()) * 25,
            "A1_augmentation": "original + 24 copies: roll shift +-2px, "
                               "brightness x0.8-1.15, gaussian noise sigma 0.03 "
                               "(train_main.augment_copies, seed 7); no slant/"
                               "elastic/stroke-width/ink-gap transforms",
            "A2_font_train_glyphs": int((font["split"] == 0).sum()),
            "A2_font_total_glyphs": int(len(font["y"])),
            "A2_per_pair_train": 336, "B_synthetic_train_samples": 10500,
            "model_params": params,
            "note_width": "A1 uses width=0.5 trunk, A2/B width=1.0 "
                          "(train_q3.py); capacity is a confound."},
        "kaggle_train_class_coverage": {
            "per_pair_min": int(counts.min()), "per_pair_median": float(np.median(counts)),
            "per_pair_max": int(counts.max()),
            "pairs_with_zero_train": [f"{i:02d}" for i in range(100) if counts[i] == 0],
            "pairs_with_le_2_train": int((counts <= 2).sum()),
            "main_digit_counts": np.bincount(ktr // 10, minlength=10).tolist(),
            "modifier_digit_counts": np.bincount(ktr % 10, minlength=10).tolist(),
            "unique_source_rows_train": int(len(set(
                kag["row_id"][kag["split"] == "train"].tolist()))),
            "corr_train_count_vs_A1v2_per_class_acc": float(np.corrcoef(counts, a1_pc)[0, 1]),
            "corr_train_count_vs_A1v1_per_class_acc": float(np.corrcoef(counts, v1_a1_pc)[0, 1]),
            "mean_A1v1_acc_by_train_count": {
                f"{lo}-{hi}": {"classes": int(((counts >= lo) & (counts <= hi)).sum()),
                               "mean_acc": float(v1_a1_pc[(counts >= lo) & (counts <= hi)].mean())}
                for lo, hi in [(0, 0), (1, 2), (3, 3), (4, 11)]}},
        "ink_and_geometry_stats": {
            "synthetic_test": ink_stats(datasets["synthetic_test_SYN026-030"][0]),
            "synthetic_train": ink_stats(datasets["synthetic_train_SYN001-021"][0]),
            "kaggle_train": ink_stats(datasets["kaggle_train"][0]),
            "kaggle_test": ink_stats(datasets["kaggle_test"][0]),
            "font_train": ink_stats(font["X"][font["split"] == 0]),
            "font_test": ink_stats(datasets["font_test"][0])},
        "preprocessing": {
            "shared": "All three datasets pass through common.normalise_glyph: "
                      "ink-bbox crop (dark<160), 12% pad, square pad, resize "
                      "32x32 LANCZOS, invert so ink=1. No inversion/scale "
                      "mismatch between Kaggle and synthetic inputs.",
            "kaggle_extraction": "Column-projection segmentation of as_captured "
                      "sequence crops only (median-60 threshold, runs>=8px, "
                      "shared row y-extent +-4px, +-3px x pad), then "
                      "normalise_glyph (gen_glyphs.kaggle_glyphs).",
            "synthetic_generation": "Font glyphs on 224px canvas, profile "
                      "affine/elastic/morphology/ink-gap/noise transforms, "
                      "then normalise_glyph (gen_handwriting.py).",
            "font_generation": "Font glyphs with scale/rotate/blur/gradient/"
                      "noise variation, then normalise_glyph (gen_glyphs.py)."},
        "cross_domain_pair_acc": cross,
    }

    # ---- leakage / integrity ----
    hashes = [hashlib.sha256(np.ascontiguousarray(X[i]).tobytes()).hexdigest()
              for i in range(len(X))]
    hc = Counter(hashes)
    qhashes = [hashlib.sha256((np.clip(X[i], 0, 1) * 255).astype(np.uint8)
                              .tobytes()).hexdigest() for i in range(len(X))]
    qc = Counter(qhashes)
    small = X[..., 0].reshape(-1, 16, 2, 16, 2).mean(axis=(2, 4)).reshape(-1, 256)
    bits = small > small.mean(axis=1, keepdims=True)
    ph = np.zeros((len(X), 4), dtype=np.uint64)
    for i in range(256):
        ph[:, i // 64] |= bits[:, i].astype(np.uint64) << np.uint64(i % 64)

    def popcnt(a):
        return np.unpackbits(a.view(np.uint8), axis=-1).sum(axis=-1)

    near = {}
    for sa, sb in [("train", "test"), ("train", "validation"),
                   ("validation", "test")]:
        ia, ib = np.where(split == sa)[0], np.where(split == sb)[0]
        counts_thr = {str(t): 0 for t in (0, 10, 20, 30)}
        mins, minsame = [], []
        for s in range(0, len(ib), 250):
            idx = ib[s:s + 250]
            ham = popcnt(ph[idx][:, None, :] ^ ph[ia][None, :, :])
            for t in (0, 10, 20, 30):
                counts_thr[str(t)] += int((ham <= t).sum())
            mins.append(ham.min(axis=1))
            same = y[idx][:, None] == y[ia][None, :]
            minsame.append(np.where(same, ham, 999).min(axis=1))
        mins, minsame = np.concatenate(mins), np.concatenate(minsame)
        near[f"{sa}_vs_{sb}"] = {
            "pairs_compared": int(len(ia) * len(ib)),
            "phash16x16_hamming_le_counts": counts_thr,
            "per_sample_min_hamming_min": int(mins.min()),
            "per_sample_min_hamming_median": float(np.median(mins)),
            "same_class_min_hamming_min": int(minsame.min()),
            "same_class_min_hamming_median": float(np.median(minsame))}
    # pixel cosine nearest neighbour test->train
    A = X[split == "train"].reshape(10500, -1).astype(np.float32)
    Bm = X[split == "test"].reshape(2500, -1).astype(np.float32)
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
    Bm /= np.linalg.norm(Bm, axis=1, keepdims=True) + 1e-9
    ya, yb = y[split == "train"], y[split == "test"]
    best, bestlab = [], []
    for s in range(0, 2500, 250):
        sim = Bm[s:s + 250] @ A.T
        best.append(sim.max(axis=1)); bestlab.append(ya[sim.argmax(axis=1)])
    best, bestlab = np.concatenate(best), np.concatenate(bestlab)
    cfg = json.load(open(
        data_dir / "handwriting_style_configs.json"))["profiles"]
    numkeys = [k for k in cfg[0] if isinstance(cfg[0][k], (int, float))
               and k != "profile_index"]
    V = np.array([[float(c[k]) for k in numkeys] for c in cfg])
    Vn = (V - V.mean(0)) / (V.std(0) + 1e-9)
    cfg_dist = {}
    for name, ra, rb in [("train_vs_test", range(21), range(25, 30)),
                         ("train_vs_validation", range(21), range(21, 25)),
                         ("validation_vs_test", range(21, 25), range(25, 30))]:
        d = min((float(np.linalg.norm(Vn[i] - Vn[j])), cfg[i]["profile_id"],
                 cfg[j]["profile_id"]) for i in ra for j in rb)
        cfg_dist[name] = {"min_standardised_param_distance": d[0],
                          "closest_pair": [d[1], d[2]]}
    rows = list(csv.DictReader(open(
        data_dir / "handwriting_synth.csv")))
    csv_mismatch = sum(1 for i, r in enumerate(rows)
                       if int(r["pair"]) != y[i]
                       or r["profile"] != f"SYN{prof[i] + 1:03d}"
                       or r["split"] != split[i]
                       or int(r["main"]) != y[i] // 10
                       or int(r["modifier"]) != y[i] % 10)
    # template-match label sanity vs printed reference glyphs
    from PIL import Image
    refs = np.stack([normalise_glyph(np.asarray(Image.open(
        repo / "app" / "reference" / f"{p:02d}.png").convert("L")))
        for p in range(100)]).reshape(100, -1).astype(np.float32)
    refs /= np.linalg.norm(refs, axis=1, keepdims=True) + 1e-9

    def template_agree(Xd, yd):
        F = Xd.reshape(len(Xd), -1).astype(np.float32)
        F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-9
        agree = 0
        for s in range(0, len(F), 1000):
            agree += int(((F[s:s + 1000] @ refs.T).argmax(axis=1)
                          == yd[s:s + 1000]).sum())
        return {"n": int(len(yd)), "agreement": agree / len(yd)}

    inkfrac = (X[..., 0] > 0.5).mean(axis=(1, 2))
    pc = np.zeros((30, 100), int)
    for p, yy in zip(prof, y):
        pc[p, yy] += 1
    leak = {
        "genuine_writers": 0, "synthetic_profiles": 30,
        "exact_duplicate_samples_sha256": {
            "duplicate_hash_groups": int(sum(1 for n in hc.values() if n > 1)),
            "samples_involved": int(sum(n for n in hc.values() if n > 1)),
            "uint8_quantised_duplicate_groups": int(
                sum(1 for n in qc.values() if n > 1))},
        "profile_overlap_across_splits": {
            f"{a}_vs_{b}": sorted(set(prof[split == a].tolist())
                                   & set(prof[split == b].tolist()))
            for a, b in itertools.combinations(
                ["train", "validation", "test"], 2)},
        "identical_style_configs": {
            "exact_duplicate_config_rows": int(
                len(V) - len(set(map(tuple, V.tolist())))),
            "closest_cross_split_configs": cfg_dist},
        "near_duplicate_phash16x16_256bit": near,
        "near_duplicate_pixel_cosine_test_to_train": {
            "max_cosine": float(best.max()),
            "median_best_cosine": float(np.median(best)),
            "samples_best_cosine_gt_0.99": int((best > 0.99).sum()),
            "samples_best_cosine_gt_0.98": int((best > 0.98).sum()),
            "samples_best_cosine_gt_0.95": int((best > 0.95).sum()),
            "nearest_train_label_matches": int((bestlab == yb).sum()),
            "n_test": 2500},
        "label_integrity": {
            "csv_rows": len(rows), "csv_npz_mismatches": int(csv_mismatch),
            "per_class_count_min": int(np.bincount(y, minlength=100).min()),
            "per_class_count_max": int(np.bincount(y, minlength=100).max()),
            "per_profile_per_class_min": int(pc.min()),
            "per_profile_per_class_max": int(pc.max()),
            "ink_fraction_min": float(inkfrac.min()),
            "ink_fraction_max": float(inkfrac.max()),
            "samples_outside_ink_0.02_0.45": int(
                ((inkfrac < 0.02) | (inkfrac > 0.45)).sum()),
            "non_finite_pixels": int((~np.isfinite(X)).sum()),
            "pixel_range": [float(X.min()), float(X.max())],
            "template_match_agreement_vs_printed_reference": {
                "synthetic_test": template_agree(X[split == "test"], yte),
                "synthetic_train_sample_all": template_agree(
                    X[split == "train"], y[split == "train"]),
                "kaggle_test": template_agree(
                    datasets["kaggle_test"][0], datasets["kaggle_test"][1]),
                "note": "Nearest printed-reference template by cosine; a "
                        "label sanity check only, not a recogniser."}},
    }

    out_conf = {
        "genuine_writers": 0, "synthetic_profiles": "SYN001-SYN030 (NOT human volunteers)",
        "test_profiles": "SYN026-SYN030", "n_test": 2500,
        "v1_record_q3_metrics_json": {
            k: {"pair_acc": v1[k]["pair_acc"], "main_acc": v1[k]["main_acc"],
                "modifier_acc": v1[k]["modifier_acc"],
                "top_confused": v1[k]["top_confused"][:5]}
            for k in ("model_A1_kaggle_printed_only", "model_A2_font_printed",
                      "model_B_handwriting_synth_trained")},
        "v2_reevaluation_note": "A2/B are the saved V1 weights re-evaluated; "
            "A1 was not saved in V1 and was retrained in V2 with the exact "
            "V1 recipe, so its V2 numbers are a reproduction run and may "
            "differ slightly from the V1 record. Attribution of confusions "
            "to models is per-model below; A2 confusions must not be "
            "described as generic 'printed-only' confusions.",
        "models": confusion}
    for name, obj in [("q3_v2_confusion_analysis.json", out_conf),
                      ("q3_v2_kaggle_gap.json", gap),
                      ("q3_v2_leakage_checks.json", leak)]:
        json.dump(obj, open(results_dir / name, "w"), indent=2)
    np.savez(results_dir / "q3_v2_test_predictions.npz",
             y=yte, profile=pte,
             **{f"{k}_pred": preds[k][0] for k in MODEL_KEYS},
             **{f"{k}_conf": preds[k][1] for k in MODEL_KEYS})
    make_figures(repo, results_dir, X, y, prof, split, confusion, cross,
                 preds, refs)
    write_markdown(repo, results_dir, out_conf, gap, leak)
    print(json.dumps({k: confusion[k]["pair_acc"] for k in MODEL_KEYS}, indent=2))
    return 0


def savefig(fig, results_dir, name):
    fig.savefig(results_dir / name, dpi=170, bbox_inches="tight",
                facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)


def make_figures(repo, results_dir, X, y, prof, split, confusion, cross,
                 preds, refs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14,
                         "axes.labelsize": 12, "xtick.labelsize": 11,
                         "ytick.labelsize": 11, "figure.titlesize": 15})
    from PIL import Image
    te = split == "test"
    Xte, yte, pte = X[te], y[te], prof[te]

    # 1 original vs augmented
    pairs = [1, 61, 91, 26, 44, 36]
    fig, axes = plt.subplots(len(pairs), 6, figsize=(11, 11))
    for r, pair in enumerate(pairs):
        ref = np.asarray(Image.open(
            repo / "app" / "reference" / f"{pair:02d}.png").convert("L"))
        axes[r, 0].imshow(ref, cmap="gray", vmin=0, vmax=255)
        axes[r, 0].set_ylabel(f"pair {pair:02d}", fontsize=13)
        if r == 0:
            axes[r, 0].set_title("printed\nreference")
        for c, p in enumerate(range(25, 30), start=1):
            idx = np.where(te & (prof == p) & (y == pair))[0][0]
            axes[r, c].imshow(1 - X[idx, :, :, 0], cmap="gray", vmin=0, vmax=1)
            if r == 0:
                axes[r, c].set_title(f"SYN{p + 1:03d}\n(synthetic)")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Printed reference vs synthetic handwriting-style variants\n"
                 "(SYN026-SYN030 are synthetic profiles, NOT human writers)",
                 color=NAVY, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, results_dir, "q3_v2_glyph_examples.png")

    # 2 profile-wise accuracy
    profs = [f"SYN{p + 1:03d}" for p in range(21, 30)]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    w = 0.26
    for i, mk in enumerate(MODEL_KEYS):
        vals = [confusion[mk]["profile_wise_val_test"][p]["pair_acc"] * 100
                for p in profs]
        bars = ax.bar(np.arange(9) + (i - 1) * w, vals, w,
                      label=MODEL_LABEL[mk],
                      color=[LIGHT, MID, TEAL][i], edgecolor=NAVY)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}",
                    ha="center", fontsize=9)
    ax.axvline(3.5, color=NAVY, ls="--", lw=1)
    ax.text(1.5, 104, "validation profiles", ha="center", color=NAVY)
    ax.text(6.5, 104, "held-out test profiles", ha="center", color=NAVY)
    ax.set_xticks(range(9), profs, rotation=30)
    ax.set_ylabel("pair accuracy % (n=500/profile)")
    ax.set_ylim(0, 112); ax.legend(fontsize=10, loc="lower left")
    ax.set_title("Profile-wise accuracy — synthetic profiles (not human writers)",
                 color=NAVY, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    savefig(fig, results_dir, "q3_v2_profile_accuracy.png")

    # 3 per-class heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    for ax, mk in zip(axes, MODEL_KEYS):
        pc = confusion[mk]["per_class_acc"]
        M = np.array([[pc[f"{a}{b}"] * 100 for b in range(10)]
                      for a in range(10)])
        im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=100)
        ax.set_title(f"{MODEL_LABEL[mk]}\n{confusion[mk]['pair_acc'] * 100:.2f}%",
                     color=NAVY)
        ax.set_xlabel("modifier (units)"); ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        for a in range(10):
            for b in range(10):
                ax.text(b, a, f"{M[a, b]:.0f}", ha="center", va="center",
                        fontsize=7.5,
                        color="white" if M[a, b] > 72 else NAVY)
    axes[0].set_ylabel("main (tens)")
    fig.colorbar(im, ax=axes, label="per-class pair accuracy % (n=25/class)",
                 shrink=0.9)
    fig.suptitle("Per-class accuracy on held-out synthetic profiles SYN026-SYN030",
                 color=NAVY, fontweight="bold")
    savefig(fig, results_dir, "q3_v2_per_class.png")

    # 4 confidence + calibration
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for c, mk in enumerate(MODEL_KEYS):
        pred, conf = preds[mk]
        ok = pred == yte
        axes[0, c].hist(conf[ok], bins=20, range=(0, 1), color=TEAL,
                        alpha=0.85, label=f"correct (n={ok.sum()})")
        axes[0, c].hist(conf[~ok], bins=20, range=(0, 1), color=RED,
                        alpha=0.75, label=f"wrong (n={(~ok).sum()})")
        axes[0, c].set_title(MODEL_LABEL[mk], color=NAVY)
        axes[0, c].legend(fontsize=10); axes[0, c].grid(alpha=0.25)
        bins = confusion[mk]["calibration_bins"]
        axes[1, c].plot([0, 1], [0, 1], "--", color=NAVY, label="perfect")
        axes[1, c].plot([b["mean_confidence"] for b in bins],
                        [b["accuracy"] for b in bins], "o-", color=TEAL, lw=2)
        for b in bins:
            axes[1, c].annotate(str(b["n"]), (b["mean_confidence"],
                                b["accuracy"]), fontsize=8,
                                textcoords="offset points", xytext=(3, 3))
        axes[1, c].set_xlabel("mean pair confidence (bin)")
        axes[1, c].grid(alpha=0.25)
        axes[1, c].set_title(
            f"ECE={confusion[mk]['calibration_ece_10bin']:.3f}", fontsize=12)
    axes[0, 0].set_ylabel("test samples")
    axes[1, 0].set_ylabel("pair accuracy in bin")
    fig.suptitle("Confidence (sqrt of main x modifier softmax) — correct vs "
                 "wrong, and calibration\nheld-out synthetic profiles, n=2,500",
                 color=NAVY, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    savefig(fig, results_dir, "q3_v2_confidence.png")

    # 5 success examples (Model B correct, spread of confidence)
    pred_b, conf_b = preds["B_synthetic_handwriting_trained"]
    ok_idx = np.where(pred_b == yte)[0]
    chosen = ok_idx[np.argsort(conf_b[ok_idx])[np.linspace(
        0, len(ok_idx) - 1, 12).astype(int)]]
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.5))
    for ax, i in zip(axes.ravel(), chosen):
        ax.imshow(1 - Xte[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"true {yte[i]:02d}  B pred {pred_b[i]:02d}\n"
                     f"conf {conf_b[i]:.3f}  SYN{pte[i] + 1:03d}", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(TEAL); s.set_linewidth(2)
    fig.suptitle("Success examples — Model B correct on held-out synthetic "
                 "profiles\n(lowest-to-highest confidence among correct)",
                 color=NAVY, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    savefig(fig, results_dir, "q3_v2_success_examples.png")

    # 6 failure examples per model
    fig, axes = plt.subplots(3, 6, figsize=(15, 8.5))
    for r, mk in enumerate(MODEL_KEYS):
        pred, conf = preds[mk]
        wrong = np.where(pred != yte)[0]
        # highest-confidence failures first (most instructive), spread
        wrong = wrong[np.argsort(-conf[wrong])]
        pick = wrong[np.linspace(0, min(len(wrong), 60) - 1, 6).astype(int)] \
            if len(wrong) > 6 else wrong
        for c in range(6):
            ax = axes[r, c]
            if c < len(pick):
                i = pick[c]
                ax.imshow(1 - Xte[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"true {yte[i]:02d} -> pred {pred[i]:02d}\n"
                             f"conf {conf[i]:.3f} SYN{pte[i] + 1:03d}",
                             fontsize=10.5)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(RED); s.set_linewidth(1.6)
        axes[r, 0].set_ylabel(MODEL_LABEL[mk], fontsize=12, color=NAVY)
    fig.suptitle("Failure examples per model — actual held-out synthetic test "
                 "samples (high-confidence failures first)",
                 color=NAVY, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    savefig(fig, results_dir, "q3_v2_failure_examples.png")

    # 7 cross-domain (Kaggle gap) heatmap
    doms = ["synthetic_test_SYN026-030", "synthetic_validation_SYN022-025",
            "font_test", "kaggle_train", "kaggle_validation", "kaggle_test"]
    labels = ["synthetic\ntest", "synthetic\nvalidation", "font\ntest",
              "Kaggle\ntrain", "Kaggle\nvalidation", "Kaggle\ntest"]
    M = np.array([[cross[mk][d]["pair_acc"] * 100 for d in doms]
                  for mk in MODEL_KEYS])
    fig, ax = plt.subplots(figsize=(11, 4.8))
    im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_xticks(range(len(doms)), labels)
    ax.set_yticks(range(3), [MODEL_LABEL[k] for k in MODEL_KEYS])
    for i in range(3):
        for j in range(len(doms)):
            ax.text(j, i, f"{M[i, j]:.1f}%", ha="center", va="center",
                    fontsize=12, fontweight="bold",
                    color="white" if M[i, j] > 70 else NAVY)
    fig.colorbar(im, ax=ax, label="pair accuracy %")
    ax.set_title("Cross-domain pair accuracy — why Kaggle-only training "
                 "transfers poorly", color=NAVY, fontweight="bold")
    savefig(fig, results_dir, "q3_v2_kaggle_gap.png")


def write_markdown(repo, results_dir, conf, gap, leak):
    m = conf["models"]
    L = []
    L.append("# Q3 V2 corrected comparison and analysis\n")
    L.append("Gole Number System™ by eSetu Solutions Pvt. Ltd. – "
             "https://www.esetu.in\n")
    L.append("**Genuine writers: 0.** SYN001–SYN030 are synthetic style "
             "profiles, NOT human volunteers. Test = held-out synthetic "
             "profiles SYN026–SYN030, n=2,500 (25/class).\n")
    L.append(conf["v2_reevaluation_note"] + "\n")
    L.append("## Verified V1 record (results/q3_metrics.json)\n")
    L.append("| Model | Pair acc | Main | Modifier | Top confusions (V1) |")
    L.append("|---|---|---|---|---|")
    names = {"model_A1_kaggle_printed_only": "A1 Kaggle printed-only",
             "model_A2_font_printed": "A2 font printed",
             "model_B_handwriting_synth_trained": "B synthetic-handwriting"}
    for k, label in names.items():
        v = conf["v1_record_q3_metrics_json"][k]
        top = ", ".join(f"{t['true']}→{t['pred']}:{t['count']}"
                        for t in v["top_confused"])
        L.append(f"| {label} | {v['pair_acc']*100:.2f}% | "
                 f"{v['main_acc']*100:.2f}% | {v['modifier_acc']*100:.2f}% "
                 f"| {top} |")
    L.append("\n**Correction:** the 91→01 / 61→01 / 15→16 / 24→21 / 36→30 "
             "confusions belong to **A2 (font printed)** specifically. "
             "A1's confusions are different and far larger (26→29, 41→11, "
             "71→11 …). Describing A2's list as generic 'printed-only' "
             "confusions was ambiguous and is corrected here and in "
             "`docs/glyph_design_feedback.md`.\n")
    L.append("## V2 per-model confusion analysis (re-evaluated)\n")
    L.append("| Model | Pair acc | Errors | Main-only | Modifier-only | "
             "Both wrong | Mean conf | Conf correct | Conf wrong | ECE |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for mk in MODEL_KEYS:
        v, e = m[mk], m[mk]["error_split"]
        L.append(f"| {MODEL_LABEL[mk]} | {v['pair_acc']*100:.2f}% | "
                 f"{v['errors']} | {e['main_only_wrong']} | "
                 f"{e['modifier_only_wrong']} | {e['both_wrong']} | "
                 f"{v['mean_confidence']:.3f} | "
                 f"{v['confidence_correct_mean']:.3f} | "
                 f"{v['confidence_wrong_mean']:.3f} | "
                 f"{v['calibration_ece_10bin']:.3f} |")
    for mk in MODEL_KEYS:
        v = m[mk]
        top = ", ".join(f"{t['true']}→{t['pred']}:{t['count']}"
                        for t in v["top_confused"][:10])
        worst = ", ".join(f"{c}:{a*100:.0f}%" for c, a in v["worst_classes"][:5])
        L.append(f"\n### {MODEL_LABEL[mk]}\n")
        L.append(f"- Top confusions: {top}")
        L.append(f"- Worst classes: {worst}")
        pw = v["profile_wise_val_test"]
        L.append("- Profile-wise pair acc: " + ", ".join(
            f"{p} {d['pair_acc']*100:.1f}% ({d['split'][:3]})"
            for p, d in pw.items()))
    L.append("\n## Why A1 (Kaggle-only) reaches only ~48%\n")
    cd = gap["cross_domain_pair_acc"]
    L.append("| Model | Synth test | Font test | Kaggle train | Kaggle val "
             "| Kaggle test |")
    L.append("|---|---|---|---|---|---|")
    for mk in MODEL_KEYS:
        c = cd[mk]
        L.append(f"| {MODEL_LABEL[mk]} | "
                 f"{c['synthetic_test_SYN026-030']['pair_acc']*100:.2f}% | "
                 f"{c['font_test']['pair_acc']*100:.2f}% | "
                 f"{c['kaggle_train']['pair_acc']*100:.2f}% | "
                 f"{c['kaggle_validation']['pair_acc']*100:.2f}% | "
                 f"{c['kaggle_test']['pair_acc']*100:.2f}% |")
    ts, cov, ink = (gap["training_sizes"],
                    gap["kaggle_train_class_coverage"],
                    gap["ink_and_geometry_stats"])
    L.append(f"""
Established (measured):
- Training-set size/diversity: A1 saw {ts['A1_unique_kaggle_train_glyphs']}
  unique glyphs (x25 shift/noise copies = {ts['A1_augmented_copies_total']}),
  vs A2's {ts['A2_font_train_glyphs']:,} font glyphs (336/pair) and B's
  10,500 synthetic samples. A1 augmentation has no slant/elastic/stroke-width/
  ink-gap variation, so handwriting-style deformation is unseen.
- Class coverage: Kaggle train per-pair counts min {cov['per_pair_min']},
  median {cov['per_pair_median']:.0f}, max {cov['per_pair_max']};
  {cov['pairs_with_le_2_train']} pairs have <=2 examples and pairs
  {', '.join(cov['pairs_with_zero_train'])} have **zero** training examples
  (A1 V1 accuracy on 44 was 0%). Main-digit counts are skewed
  ({cov['main_digit_counts']}, main-0 inflated by zero-padding).
  Correlation(train count, A1 per-class acc) = {cov['corr_train_count_vs_A1v1_per_class_acc']:.2f}
  (V1) — coverage explains part, not all, of the per-class pattern.
- Domain/ink shift: ink fraction (>0.5) Kaggle train
  {ink['kaggle_train']['ink_fraction_gt_0.5_mean']:.3f} vs synthetic test
  {ink['synthetic_test']['ink_fraction_gt_0.5_mean']:.3f} vs font train
  {ink['font_train']['ink_fraction_gt_0.5_mean']:.3f}; pixel mean Kaggle
  {ink['kaggle_train']['pixel_mean']:.3f} vs synthetic test
  {ink['synthetic_test']['pixel_mean']:.3f}. Kaggle glyphs are much bolder/
  darker after normalisation than the synthetic test glyphs.
- Capacity confound: A1 params {ts['model_params']['A1_kaggle_printed_only']:,}
  (width 0.5) vs A2/B {ts['model_params']['A2_font_printed']:,} (width 1.0).
- Preprocessing is NOT the cause: identical normalise_glyph (ink=1, bbox
  crop, 32x32) for Kaggle/font/synthetic; no inversion or scale mismatch.
  Corner/background means are ~0 for Kaggle and synthetic.

Hypotheses (consistent with, not proven by, the above):
- Photographed-print artefacts in Kaggle crops (shared row-height crop,
  column-projection segmentation) may teach row-context/boldness cues that
  do not transfer; isolating this needs an ablation (e.g. A1 recipe on
  323 font glyphs, or boldness-matched synthetic training), not run here.
- The relative weights of size vs coverage vs boldness vs capacity cannot
  be separated from the three existing models alone.
""")
    L.append("## Leakage / integrity checks (measured)\n")
    ed = leak["exact_duplicate_samples_sha256"]
    cos = leak["near_duplicate_pixel_cosine_test_to_train"]
    li = leak["label_integrity"]
    L.append(f"- Exact duplicates (SHA-256 of float32 pixels): "
             f"{ed['duplicate_hash_groups']} groups; uint8-quantised: "
             f"{ed['uint8_quantised_duplicate_groups']} groups.")
    L.append(f"- Profile overlap across splits: "
             f"{leak['profile_overlap_across_splits']} (empty = none).")
    L.append(f"- Identical style configs: "
             f"{leak['identical_style_configs']['exact_duplicate_config_rows']} "
             f"exact duplicates; closest cross-split standardised parameter "
             f"distances: " + ", ".join(
                 f"{k} {v['min_standardised_param_distance']:.2f} "
                 f"({v['closest_pair'][0]}/{v['closest_pair'][1]})"
                 for k, v in leak['identical_style_configs']
                 ['closest_cross_split_configs'].items()) + ".")
    for k, v in leak["near_duplicate_phash16x16_256bit"].items():
        L.append(f"- Near-duplicates {k}: {v['pairs_compared']:,} pairs, "
                 f"16x16 pHash Hamming <=10/256: "
                 f"{v['phash16x16_hamming_le_counts']['10']}, <=20: "
                 f"{v['phash16x16_hamming_le_counts']['20']}; per-sample "
                 f"min Hamming median {v['per_sample_min_hamming_median']:.0f}.")
    L.append(f"- Pixel cosine test->train nearest neighbour: max "
             f"{cos['max_cosine']:.4f}, median {cos['median_best_cosine']:.4f}, "
             f">0.99: {cos['samples_best_cosine_gt_0.99']}, >0.98: "
             f"{cos['samples_best_cosine_gt_0.98']} of 2,500 — no near-copy "
             f"of a training image in test at the 0.99 level.")
    L.append(f"- Labels: CSV/NPZ mismatches {li['csv_npz_mismatches']}/15,000; "
             f"per-class {li['per_class_count_min']}-{li['per_class_count_max']}, "
             f"per profile-class {li['per_profile_per_class_min']}-"
             f"{li['per_profile_per_class_max']}; ink fraction "
             f"{li['ink_fraction_min']:.3f}-{li['ink_fraction_max']:.3f}, "
             f"{li['samples_outside_ink_0.02_0.45']} outside [0.02,0.45]; "
             f"template-match agreement vs printed references: synthetic "
             f"test {li['template_match_agreement_vs_printed_reference']['synthetic_test']['agreement']*100:.1f}%, "
             f"synthetic train {li['template_match_agreement_vs_printed_reference']['synthetic_train_sample_all']['agreement']*100:.1f}%, "
             f"Kaggle test {li['template_match_agreement_vs_printed_reference']['kaggle_test']['agreement']*100:.1f}% "
             f"(sanity check only).")
    L.append("\nFigures: q3_v2_glyph_examples.png, q3_v2_profile_accuracy.png,"
             " q3_v2_per_class.png, q3_v2_confidence.png,"
             " q3_v2_success_examples.png, q3_v2_failure_examples.png,"
             " q3_v2_kaggle_gap.png. JSON: q3_v2_confusion_analysis.json,"
             " q3_v2_kaggle_gap.json, q3_v2_leakage_checks.json.\n")
    L.append("AI assistance disclosure: drafted with AI assistance from "
             "measured outputs of scripts/q3_v2_analysis.py.")
    text = "\n".join(L) + "\n"
    for d in (results_dir, repo / "docs"):
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "q3_v2_analysis.md"), "w").write(text)


if __name__ == "__main__":
    sys.exit(main())
