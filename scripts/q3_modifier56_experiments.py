"""Q3 modifier 5-vs-6 improvement attempts for the pen-styles B2 model.

Protocol (fixed before running candidates):
- Train split SIM01-SIM21 only for training (targeted augmentation is
  generated from train-split samples only); validation SIM22-SIM25 for
  early stopping / calibration / candidate selection; held-out test
  SIM26-SIM30 evaluated once per candidate, never used for tuning.
- Adoption rule: a candidate replaces B2 only if validation pair
  accuracy improves over B2 AND held-out test pair accuracy is not
  degraded vs B2's 97.84%. Otherwise B2 is kept.
- All profiles are virtual/synthetic (SIM01-SIM30); genuine writers = 0.
  No human-writer claim is made anywhere in these experiments.

Candidates (each fine-tunes a clone of the A2 font-printed weights with
the B2 recipe -- Adam 3e-4, batch 128, max 14 epochs, EarlyStopping on
validation loss patience 5, restore best -- unless stated):
  CAL    B2 + modifier-head logit bias for class 5, grid-searched on
         validation only (plus temperature-scaling analysis, which
         cannot change argmax predictions).
  CW     Modifier-head class-weighted CE, weights 3x for modifier
         classes 5 and 6 (symmetric), mean-normalised.
  FOCAL  Modifier-head focal loss gamma=2; main head plain CE.
  AUG    Targeted augmentation: 2 extra affine/thickness-augmented
         copies of every train sample with modifier 5 or 6.
  LONG   30 epochs, AdamW (weight decay 1e-4) + cosine LR decay,
         label smoothing 0.05 on both heads, EarlyStopping patience 8.
  COMBO_DATA  B2 recipe on pen-styles train + our synthetic SYN001-021
         train profiles (both synthetic; validation still pen-styles
         SIM22-SIM25 only).

Candidate weights are written to results/q3mod56/ with a standard
cross-entropy compile (custom training losses are not needed to load
them); predictions are identical to the training-loss models.
Results JSON: results/q3mod56/attempts.json (integrated by hand into
results/q3_penstyles_metrics.json after the adoption decision).

Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in
AI assistance disclosure: prepared with AI assistance; all numbers measured.
"""
import argparse, collections, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
OUT = ROOT / "results" / "q3mod56"
SEED = 20261225


def evaluate(model, X, y, prof):
    mp, up = model.predict(X, batch_size=256, verbose=0)
    return metrics_from_probs(mp, up, y, prof)


def metrics_from_probs(mp, up, y, prof):
    pred = mp.argmax(1) * 10 + up.argmax(1)
    conf = np.sqrt(mp.max(1) * up.max(1))
    correct = (pred == y).astype(float)
    ece = 0.0
    for lo in np.arange(0, 1, 0.1):
        m = (conf >= lo) & (conf < lo + 0.1 if lo < 0.9 else conf <= 1.0)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    pairs = collections.Counter((int(t), int(p)) for t, p in zip(y, pred) if t != p)
    top = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    return {
        "pair_acc": float(correct.mean()), "n": int(len(y)),
        "errors": int((pred != y).sum()),
        "main_acc": float((mp.argmax(1) == y // 10).mean()),
        "modifier_acc": float((up.argmax(1) == y % 10).mean()),
        "error_split": {
            "main_only_wrong": int(((mp.argmax(1) != y // 10) & (up.argmax(1) == y % 10)).sum()),
            "modifier_only_wrong": int(((mp.argmax(1) == y // 10) & (up.argmax(1) != y % 10)).sum()),
            "both_wrong": int(((mp.argmax(1) != y // 10) & (up.argmax(1) != y % 10)).sum())},
        "modifier_5_to_6": int(((y % 10 == 5) & (up.argmax(1) == 6)).sum()),
        "modifier_6_to_5": int(((y % 10 == 6) & (up.argmax(1) == 5)).sum()),
        "modifier_5_n": int((y % 10 == 5).sum()),
        "modifier_6_n": int((y % 10 == 6).sum()),
        "ece": float(ece),
        "top_confused": [{"true": f"{t:02d}", "pred": f"{p:02d}", "count": n}
                         for (t, p), n in top],
        "profile_wise_pair_acc": {
            f"SIM{int(p):02d}": float((pred[prof == p] == y[prof == p]).mean())
            for p in sorted(set(prof.tolist()))},
    }


def main(argv=None):
    global OUT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="data directory (default: <repo>/data)")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models",
                        help="model directory (default: <repo>/models)")
    parser.add_argument("--out-dir", type=Path, default=OUT,
                        help="candidate weights/results directory "
                             "(default: <repo>/results/q3mod56)")
    args = parser.parse_args(argv)
    OUT = args.out_dir
    required = [args.data_dir / "pen_styles_processed.npz",
                args.data_dir / "handwriting_synth.npz",
                args.models_dir / "gole_two_head_fontonly.keras",
                args.models_dir / "gole_q3_b2_penstyles.keras"]
    missing = [q for q in required if not q.is_file()]
    if missing:
        print("Missing required input(s):", file=sys.stderr)
        for q in missing:
            print(f"  {q}", file=sys.stderr)
        print("Setup: the pen-styles dataset is not redistributed in this "
              "repo; extract it under data/pen_styles/ and run "
              "scripts/q3_penstyles.py to create "
              "data/pen_styles_processed.npz and the B2 weights. Run "
              "scripts/gen_handwriting.py for data/handwriting_synth.npz. "
              "models/gole_two_head_fontonly.keras is included in this "
              "repo (see models/README.md).", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    import tensorflow as tf
    from tensorflow import keras
    from common import set_seeds

    d = np.load(args.data_dir / "pen_styles_processed.npz",
                allow_pickle=True)
    X, y, prof = d["X"], d["y"], d["profile"]
    split = d["split"].astype(str)
    tr, va, te = split == "train", split == "validation", split == "test"
    assert sorted(set(prof[tr].tolist())) == list(range(1, 22))
    assert sorted(set(prof[va].tolist())) == list(range(22, 26))
    assert sorted(set(prof[te].tolist())) == list(range(26, 31))

    def targets(yy):
        return {"main": yy // 10, "modifier": yy % 10}

    a2 = tf.keras.models.load_model(
        args.models_dir / "gole_two_head_fontonly.keras")
    b2 = tf.keras.models.load_model(
        args.models_dir / "gole_q3_b2_penstyles.keras")

    results = {"protocol": {
        "train_profiles": "SIM01-SIM21 (n=10500)",
        "validation_profiles": "SIM22-SIM25 (n=2000), selection/calibration only",
        "test_profiles": "SIM26-SIM30 (n=2500), evaluated once per candidate",
        "adoption_rule": "validation pair_acc > B2 validation AND test "
                         "pair_acc >= 0.9784 (B2 test)",
        "genuine_writers": 0,
        "profiles": "virtual/synthetic only, not human writers"},
        "candidates": {}}

    # ---- baseline B2 (validation for selection reference; test once to
    # verify the recorded 97.84% and exact 5<->6 counts) ----
    base_val = evaluate(b2, X[va], y[va], prof[va])
    base_test = evaluate(b2, X[te], y[te], prof[te])
    results["baseline_B2"] = {"validation": base_val, "test": base_test}
    print("B2 val", base_val["pair_acc"], base_val["errors"],
          "5->6", base_val["modifier_5_to_6"], "6->5", base_val["modifier_6_to_5"],
          "| test", base_test["pair_acc"], base_test["errors"],
          "5->6", base_test["modifier_5_to_6"], "6->5", base_test["modifier_6_to_5"],
          flush=True)
    assert abs(base_test["pair_acc"] - 0.9784) < 1e-9

    # ---- CAL: logit-bias + temperature analysis on validation only ----
    mp_v, up_v = b2.predict(X[va], batch_size=256, verbose=0)
    yv = y[va]
    best = None
    for delta in np.arange(-1.5, 1.5001, 0.01):
        lu = np.log(np.clip(up_v, 1e-12, 1)); lu[:, 5] += delta
        # renormalise for NLL
        lu = lu - lu.max(1, keepdims=True)
        p = np.exp(lu); p /= p.sum(1, keepdims=True)
        pred = mp_v.argmax(1) * 10 + p.argmax(1)
        acc = float((pred == yv).mean())
        nll = float(-np.log(np.clip(p[np.arange(len(yv)), yv % 10], 1e-12, 1)).mean())
        key = (acc, -abs(float(delta)), -nll)
        if best is None or key > best[0]:
            best = (key, float(delta), acc, nll)
    _, delta_star, cal_val_acc, cal_nll = best
    # temperature scaling (modifier head) on validation: NLL/ECE only
    temp_rows = []
    for T in [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 2.0]:
        lu = np.log(np.clip(up_v, 1e-12, 1)) / T
        lu = lu - lu.max(1, keepdims=True)
        p = np.exp(lu); p /= p.sum(1, keepdims=True)
        nll = float(-np.log(np.clip(p[np.arange(len(yv)), yv % 10], 1e-12, 1)).mean())
        temp_rows.append({"T": T, "modifier_nll": nll})
    cal = {"delta_class5_logit": delta_star,
           "validation_pair_acc_at_delta": cal_val_acc,
           "validation_modifier_nll_at_delta": cal_nll,
           "temperature_scaling_validation": temp_rows,
           "note": "temperature scaling cannot change argmax pair "
                   "predictions; only the class-5 logit bias can"}
    if abs(delta_star) > 1e-9:
        cal_model = keras.models.clone_model(b2)
        cal_model.set_weights(b2.get_weights())
        layer = cal_model.get_layer("modifier")
        w, b = layer.get_weights()
        b = b.copy(); b[5] += delta_star
        layer.set_weights([w, b])
        cal_model.compile(optimizer=keras.optimizers.Adam(3e-4), loss={
            "main": "sparse_categorical_crossentropy",
            "modifier": "sparse_categorical_crossentropy"})
        cal["validation"] = evaluate(cal_model, X[va], y[va], prof[va])
        cal["test"] = evaluate(cal_model, X[te], y[te], prof[te])  # once
        cal_model.save(os.path.join(OUT, "CAL.keras"))
    results["candidates"]["CAL_logit_bias"] = cal
    json.dump(results, open(os.path.join(OUT, "attempts.json"), "w"),
              indent=2)
    print("CAL delta", delta_star, "val", cal_val_acc,
          "test", cal.get("test", {}).get("pair_acc"), flush=True)

    # ---- training candidates ----
    def weighted_modifier_loss(y_true, y_pred):
        w = tf.constant([1, 1, 1, 1, 1, 3, 3, 1, 1, 1], tf.float32) / 1.4
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        ce = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
        return ce * tf.gather(w, y_true)

    def focal_modifier_loss(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        p = tf.clip_by_value(
            tf.gather(y_pred, y_true, axis=1, batch_dims=1), 1e-7, 1.0)
        return -((1.0 - p) ** 2) * tf.math.log(p)

    def augmented_train():
        """2 augmented copies of train modifier-5/6 samples (train only)."""
        from scipy import ndimage
        rng = np.random.default_rng(123)
        mask = tr & np.isin(y % 10, [5, 6])
        Xs, ys = X[mask, :, :, 0], y[mask]
        aug_X, aug_y = [], []
        for _ in range(2):
            for img, lab in zip(Xs, ys):
                ang = np.deg2rad(rng.uniform(-8, 8))
                scale = rng.uniform(0.9, 1.1)
                shear = rng.uniform(-0.12, 0.12)
                shift = rng.uniform(-2, 2, 2)
                ca, sa = np.cos(ang), np.sin(ang)
                mat = np.array([[ca, -sa], [sa, ca]]) @ \
                    np.array([[1.0, shear], [0.0, 1.0]]) / scale
                centre = np.array([15.5, 15.5])
                offset = centre - mat @ centre + shift
                out = ndimage.affine_transform(
                    img, mat, offset=offset, order=1, mode="constant",
                    cval=0.0)
                r = rng.random()
                if r < 0.25:
                    out = ndimage.grey_dilation(out, size=(3, 3))
                elif r < 0.5:
                    out = ndimage.grey_erosion(out, size=(3, 3))
                out = np.clip(out * rng.uniform(0.85, 1.0), 0, 1)
                aug_X.append(out.astype(np.float32)); aug_y.append(lab)
        Xa = np.concatenate([X[tr], np.array(aug_X)[..., None]], 0)
        ya = np.concatenate([y[tr], np.array(aug_y)], 0)
        idx = rng.permutation(len(ya))
        return Xa[idx], ya[idx]

    def combo_train():
        hw = np.load(args.data_dir / "handwriting_synth.npz")
        m = hw["profile"] <= 20  # SYN001-SYN021 train profiles only
        Xa = np.concatenate([X[tr], hw["X"][m]], 0)
        ya = np.concatenate([y[tr], hw["y"][m]], 0)
        idx = np.random.default_rng(123).permutation(len(ya))
        return Xa[idx], ya[idx]

    specs = []
    specs.append(("CW_modifier_class_weight_3x", dict(
        loss={"main": "sparse_categorical_crossentropy",
              "modifier": weighted_modifier_loss})))
    specs.append(("FOCAL_modifier_gamma2", dict(
        loss={"main": "sparse_categorical_crossentropy",
              "modifier": focal_modifier_loss})))
    specs.append(("AUG_targeted_modifier56_x2", dict(
        loss={"main": "sparse_categorical_crossentropy",
              "modifier": "sparse_categorical_crossentropy"},
        data="aug")))
    specs.append(("LONG_30ep_adamw_labelsmooth", dict(
        loss={"main": keras.losses.SparseCategoricalCrossentropy(
                  label_smoothing=0.05),
              "modifier": keras.losses.SparseCategoricalCrossentropy(
                  label_smoothing=0.05)},
        epochs=30, patience=8, long=True)))
    specs.append(("COMBO_DATA_pen_plus_syn_train", dict(
        loss={"main": "sparse_categorical_crossentropy",
              "modifier": "sparse_categorical_crossentropy"},
        data="combo")))

    for name, spec in specs:
        set_seeds(SEED)
        t0 = time.time()
        if spec.get("data") == "aug":
            Xtr, ytr = augmented_train()
        elif spec.get("data") == "combo":
            Xtr, ytr = combo_train()
        else:
            Xtr, ytr = X[tr], y[tr]
        model = keras.models.clone_model(a2)
        model.set_weights(a2.get_weights())
        if spec.get("long"):
            steps = int(np.ceil(len(ytr) / 128)) * spec["epochs"]
            sched = keras.optimizers.schedules.CosineDecay(
                3e-4, steps, alpha=0.05)
            opt = keras.optimizers.AdamW(learning_rate=sched,
                                         weight_decay=1e-4)
        else:
            opt = keras.optimizers.Adam(3e-4)
        model.compile(optimizer=opt, loss=spec["loss"])
        hist = model.fit(
            Xtr, targets(ytr), validation_data=(X[va], targets(y[va])),
            epochs=spec.get("epochs", 14), batch_size=128, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=spec.get("patience", 5),
                restore_best_weights=True)])
        # re-save with standard compile so the file loads without
        # custom loss objects; weights/predictions unchanged
        clean = keras.models.clone_model(a2)
        clean.set_weights(model.get_weights())
        clean.compile(optimizer=keras.optimizers.Adam(3e-4), loss={
            "main": "sparse_categorical_crossentropy",
            "modifier": "sparse_categorical_crossentropy"})
        clean.save(os.path.join(OUT, name + ".keras"))
        val = evaluate(clean, X[va], y[va], prof[va])
        test = evaluate(clean, X[te], y[te], prof[te])  # once per candidate
        results["candidates"][name] = {
            "train_n": int(len(ytr)),
            "epochs_run": len(hist.history["loss"]),
            "best_val_loss_training_scale": float(min(hist.history["val_loss"])),
            "validation": val, "test": test,
            "seconds": round(time.time() - t0, 1)}
        print(name, "train_n", len(ytr), "epochs", len(hist.history["loss"]),
              "val", val["pair_acc"], val["errors"],
              "5->6", val["modifier_5_to_6"], "6->5", val["modifier_6_to_5"],
              "| test", test["pair_acc"], test["errors"],
              "5->6", test["modifier_5_to_6"], "6->5", test["modifier_6_to_5"],
              f"({time.time()-t0:.0f}s)", flush=True)
        json.dump(results, open(os.path.join(OUT, "attempts.json"), "w"),
                  indent=2)

    json.dump(results, open(os.path.join(OUT, "attempts.json"), "w"), indent=2)
    print("DONE", OUT / "attempts.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
