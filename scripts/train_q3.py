"""Q3: printed-only vs synthetic-handwriting-trained comparison on
held-out synthetic profiles (NOT human writers; genuine writers = 0)."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling scripts
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from common import set_seeds
from model import build_two_head
# --- helpers copied from train_main.py so this script is self-contained
# in this repository (identical implementations) ---
def targets(y):
    return {"main": y // 10, "modifier": y % 10}


def pair_acc(model, X, y):
    mp, up = model.predict(X, batch_size=256, verbose=0)
    pred = mp.argmax(1) * 10 + up.argmax(1)
    return {"pair_acc": float((pred == y).mean()),
            "main_acc": float((mp.argmax(1) == y // 10).mean()),
            "modifier_acc": float((up.argmax(1) == y % 10).mean()),
            "n": int(len(y))}


def augment_copies(X, y, copies=24, seed=7):
    """Shift/noise/brightness copies of small real dataset for fine-tune."""
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for _ in range(copies):
        a = np.roll(X, shift=(rng.integers(-2, 3), rng.integers(-2, 3)),
                    axis=(1, 2))
        a = np.clip(a * rng.uniform(0.8, 1.15) +
                    rng.normal(0, 0.03, a.shape), 0, 1)
        Xs.append(a.astype(np.float32)); ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)


ROOT = Path(__file__).resolve().parents[1]  # repo root

# Expected repo layout (all paths below are repo-relative):
#   data/kaggle/{metadata.csv,labels.csv,images/...}  Kaggle dataset
#       (scripts/download_dataset.py; not redistributed, see README)
#   data/*.npz, data/labels_train/, data/labels_eval/  generated data
#   models/   trained model files (added by the coordinator / training)
#   results/  metrics JSON + plots written by the training/eval scripts
#   node_modules/  from `npm install @gole-number-system/gole-core`
#       (bundles the official GoleStandard fonts; or set $GOLE_PUA_TTF)


def full_metrics(model, X, y):
    from sklearn.metrics import precision_recall_fscore_support
    mp, up = model.predict(X, batch_size=256, verbose=0)
    pred = mp.argmax(1) * 10 + up.argmax(1)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0)
    conf = np.sqrt(mp.max(1) * up.max(1))
    # confusion top pairs
    pairs = {}
    for t, p in zip(y, pred):
        if t != p:
            pairs[(int(t), int(p))] = pairs.get((int(t), int(p)), 0) + 1
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:15]
    per_class = {}
    for c in range(100):
        m = y == c
        if m.any():
            per_class[f"{c:02d}"] = float((pred[m] == y[m]).mean())
    return {"pair_acc": float((pred == y).mean()),
            "main_acc": float((mp.argmax(1) == y // 10).mean()),
            "modifier_acc": float((up.argmax(1) == y % 10).mean()),
            "macro_precision": float(prec), "macro_recall": float(rec),
            "macro_f1": float(f1), "n": int(len(y)),
            "mean_confidence": float(conf.mean()),
            "confidence_correct": float(conf[pred == y].mean())
            if (pred == y).any() else None,
            "confidence_wrong": float(conf[pred != y].mean())
            if (pred != y).any() else None,
            "top_confused": [{"true": f"{t:02d}", "pred": f"{p:02d}",
                              "count": n} for (t, p), n in top],
            "per_class_acc": per_class}, pred


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="input data directory (default: <repo>/data)")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models",
                        help="model directory (default: <repo>/models)")
    parser.add_argument("--results-dir", type=Path,
                        default=ROOT / "results",
                        help="output results directory "
                             "(default: <repo>/results)")
    args = parser.parse_args(argv)
    required = [args.data_dir / "handwriting_synth.npz",
                args.data_dir / "kaggle_glyphs.npz",
                args.models_dir / "gole_two_head_fontonly.keras"]
    missing = [q for q in required if not q.is_file()]
    if missing:
        print("Missing required input(s):", file=sys.stderr)
        for q in missing:
            print(f"  {q}", file=sys.stderr)
        print("Setup: `python scripts/gen_handwriting.py` creates "
              "data/handwriting_synth.npz (needs the official font, see "
              "README). data/kaggle_glyphs.npz is the extracted Kaggle "
              "glyph set (Kaggle data is not redistributed; download it "
              "with scripts/download_dataset.py under your own account "
              "and place the extracted glyphs file there, or pass "
              "--data-dir). models/gole_two_head_fontonly.keras is "
              "included in this repo (see models/README.md).",
              file=sys.stderr)
        return 2
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    set_seeds()
    import tensorflow as tf
    from tensorflow import keras
    hw = np.load(args.data_dir / "handwriting_synth.npz")
    X, y, prof = hw["X"], hw["y"], hw["profile"]
    tr, va, te = prof <= 20, (prof >= 21) & (prof <= 24), prof >= 25
    print("handwriting splits", tr.sum(), va.sum(), te.sum())
    results = {"genuine_writers": 0, "synthetic_profiles": 30,
               "split_profiles": {"train": "SYN001-SYN021",
                                  "validation": "SYN022-SYN025",
                                  "test": "SYN026-SYN030"}}
    # Model A1: Kaggle printed-only (train split glyphs, augmented)
    kag = np.load(args.data_dir / "kaggle_glyphs.npz")
    ks = kag["split"]
    Xa, ya = augment_copies(kag["X"][ks == "train"],
                            kag["y"][ks == "train"], copies=24)
    a1 = build_two_head(width=0.5)
    a1.fit(Xa, targets(ya), epochs=14, batch_size=64, verbose=2)
    results["model_A1_kaggle_printed_only"], _ = full_metrics(
        a1, X[te], y[te])
    # Model A2: font-printed model (shared main, font-only weights)
    a2 = tf.keras.models.load_model(
        args.models_dir / "gole_two_head_fontonly.keras")
    results["model_A2_font_printed"], _ = full_metrics(a2, X[te], y[te])
    # Model B: fine-tune A2 on synthetic handwriting train profiles
    b = keras.models.clone_model(a2); b.set_weights(a2.get_weights())
    b.compile(optimizer=keras.optimizers.Adam(3e-4),
              loss={"main": "sparse_categorical_crossentropy",
                    "modifier": "sparse_categorical_crossentropy"})
    hist = b.fit(X[tr], targets(y[tr]),
                 validation_data=(X[va], targets(y[va])),
                 epochs=14, batch_size=128, verbose=2,
                 callbacks=[keras.callbacks.EarlyStopping(
                     monitor="val_loss", patience=5,
                     restore_best_weights=True)])
    results["model_B_handwriting_synth_trained"], pred = full_metrics(
        b, X[te], y[te])
    results["model_B_epochs"] = len(hist.history["loss"])
    b.save(args.models_dir / "gole_handwriting_synth.keras")
    # confusion matrix plot (pair level, aggregated main/modifier errors)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    names = ["A1 Kaggle\nprinted-only", "A2 font\nprinted", "B synthetic\nhandwriting"]
    accs = [results[k]["pair_acc"] for k in
            ("model_A1_kaggle_printed_only", "model_A2_font_printed",
             "model_B_handwriting_synth_trained")]
    ax.bar(names, [a * 100 for a in accs], color=["#7aa7c7", "#3d7ea6",
                                                  "#0f766e"])
    ax.set_ylabel("pair accuracy % (held-out synthetic profiles)")
    ax.set_ylim(0, 100)
    for i, a in enumerate(accs):
        ax.text(i, a * 100 + 1, f"{a*100:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(args.results_dir / "q3_model_comparison.png",
                dpi=150)
    print(json.dumps({k: v for k, v in results.items()
                      if not isinstance(v, dict) or "pair_acc" in v},
                     indent=2)[:4000])
    json.dump(results, open(args.results_dir / "q3_metrics.json", "w"),
              indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
