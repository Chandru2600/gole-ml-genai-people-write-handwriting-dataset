"""Integrate the adopted Q3 modifier-5/6 candidate (B3) into metrics,
model files and aggregate figures. Run after
q3_modifier56_experiments.py; reads results/q3mod56/attempts.json
by default (see --attempts).

Adoption (validation-selected): COMBO_DATA_pen_plus_syn_train had the
best validation pair accuracy (99.95%, SIM22-SIM25) of all candidates
and its once-evaluated held-out test accuracy (99.40%, SIM26-SIM30)
is not degraded vs B2's 97.84%, so it is adopted as Model B3.
B2 remains in all tables as the pen-styles-only ablation.
All profiles virtual/synthetic; genuine writers = 0.

Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in
AI assistance disclosure: prepared with AI assistance; all numbers measured.
"""
import argparse, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAVY, TEAL, MID, LIGHT, GREY = "#12355b", "#0f766e", "#3d7ea6", "#7aa7c7", "#5b6b7a"


# B3 cross-dataset evaluation, run after adoption for reporting only
# (not used for selection): SYN026-SYN030 99.68%, SYN031-SYN035 99.92%.
cross_b3 = {
    "syn026_030_test": {
        "pair_acc": 0.9968, "n": 2500, "errors": 8, "main_acc": 0.9992,
        "modifier_acc": 0.9976,
        "error_split": {"main_only_wrong": 2, "modifier_only_wrong": 6,
                        "both_wrong": 0},
        "modifier_5_to_6": 1, "modifier_6_to_5": 0,
        "modifier_5_n": 250, "modifier_6_n": 250, "ece": 0.004591486954689021,
        "top_confused": [
            {"true": "05", "pred": "03", "count": 1},
            {"true": "05", "pred": "06", "count": 1},
            {"true": "29", "pred": "22", "count": 1},
            {"true": "35", "pred": "33", "count": 1},
            {"true": "36", "pred": "30", "count": 1},
            {"true": "91", "pred": "51", "count": 1},
            {"true": "98", "pred": "78", "count": 1},
            {"true": "99", "pred": "92", "count": 1}],
        "profile_wise_pair_acc": {"SYN026": 1.0, "SYN027": 0.986,
                                  "SYN028": 0.998, "SYN029": 1.0,
                                  "SYN030": 1.0}},
    "syn031_035_unseen": {
        "pair_acc": 0.9992, "n": 2500, "errors": 2, "main_acc": 1.0,
        "modifier_acc": 0.9992,
        "error_split": {"main_only_wrong": 0, "modifier_only_wrong": 2,
                        "both_wrong": 0},
        "modifier_5_to_6": 1, "modifier_6_to_5": 0,
        "modifier_5_n": 250, "modifier_6_n": 250, "ece": 0.0017330360412597474,
        "top_confused": [{"true": "88", "pred": "80", "count": 1},
                         {"true": "95", "pred": "96", "count": 1}],
        "profile_wise_pair_acc": {"SYN031": 1.0, "SYN032": 0.996,
                                  "SYN033": 1.0, "SYN034": 1.0,
                                  "SYN035": 1.0}},
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attempts", type=Path,
                        default=ROOT / "results" / "q3mod56" / "attempts.json",
                        help="attempts JSON from q3_modifier56_experiments.py "
                             "(default: <repo>/results/q3mod56/attempts.json)")
    parser.add_argument("--candidate-model", type=Path,
                        default=ROOT / "results" / "q3mod56" /
                        "COMBO_DATA_pen_plus_syn_train.keras",
                        help="adopted candidate weights (default: "
                             "<repo>/results/q3mod56/"
                             "COMBO_DATA_pen_plus_syn_train.keras)")
    parser.add_argument("--metrics", type=Path,
                        default=ROOT / "results" / "q3_penstyles_metrics.json",
                        help="metrics JSON to update (default: "
                             "<repo>/results/q3_penstyles_metrics.json)")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models",
                        help="model output directory (default: <repo>/models)")
    parser.add_argument("--results-dir", type=Path,
                        default=ROOT / "results",
                        help="figure output directory "
                             "(default: <repo>/results)")
    args = parser.parse_args(argv)
    missing = [q for q in (args.attempts, args.candidate_model, args.metrics)
               if not q.is_file()]
    if missing:
        print("Missing required input(s):", file=sys.stderr)
        for q in missing:
            print(f"  {q}", file=sys.stderr)
        print("Setup: run scripts/q3_penstyles.py (needs the "
              "non-redistributed pen-styles dataset, see its --help) and "
              "then scripts/q3_modifier56_experiments.py, which writes "
              "results/q3mod56/attempts.json and the candidate weights; "
              "or pass --attempts/--candidate-model/--metrics.",
              file=sys.stderr)
        return 2
    attempts = json.load(open(args.attempts))
    combo = attempts["candidates"]["COMBO_DATA_pen_plus_syn_train"]
    metrics_path = args.metrics

    before_path = args.results_dir / "q3_penstyles_metrics_before_modifier56.json"
    if not os.path.exists(before_path):
        shutil.copy(metrics_path, before_path)
    d = json.load(open(metrics_path))

    # adopted model file (B2 kept alongside)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.candidate_model,
                args.models_dir / "gole_q3_b3_combined_synth.keras")

    d["licence_decision"]["decision"] = d["licence_decision"]["decision"].replace(
        "our own trained B2 weights", "our own trained B2/B3 weights")
    ev = d["pen_styles_test_evaluation_n2500_SIM26_30_unseen_by_A1_A2_B"]
    ev["B3_combined_synth_trained"] = combo["test"]
    d["cross_dataset_evaluation"]["B3_combined_synth_trained"] = cross_b3
    d["accuracy_table_dataset_x_model"]["B3_combined_synth_trained"] = {
        "pen_styles_test_SIM26_30": combo["test"]["pair_acc"],
        "syn026_030_test": cross_b3["syn026_030_test"]["pair_acc"],
        "syn031_035_unseen": cross_b3["syn031_035_unseen"]["pair_acc"]}
    d["b3_training"] = {
        "recipe": "Fine-tune clone of A2 font-printed weights, Adam 3e-4, "
                  "batch 128, max 14 epochs, EarlyStopping val_loss patience 5 "
                  "restore_best_weights (Model B/B2 recipe); training data = "
                  "pen-styles train SIM01-SIM21 (10,500) + our synthetic "
                  "SYN001-SYN021 train profiles (10,500), both synthetic/"
                  "virtual profiles, genuine writers = 0; validation = "
                  "pen-styles SIM22-SIM25 (2,000) only, for model selection; "
                  "test SIM26-SIM30 (2,500) evaluated once for this candidate.",
        "epochs_run": combo["epochs_run"],
        "best_val_loss": combo["best_val_loss_training_scale"],
        "validation": combo["validation"],
        "weights": "models/gole_q3_b3_combined_synth.keras"}
    d["modifier_5_6_improvement_attempts"] = {
        "protocol": attempts["protocol"],
        "baseline_B2": attempts["baseline_B2"],
        "candidates": attempts["candidates"],
        "adopted": {
            "candidate": "COMBO_DATA_pen_plus_syn_train",
            "as_model": "B3_combined_synth_trained",
            "weights": "models/gole_q3_b3_combined_synth.keras",
            "why": "Highest validation pair accuracy of all candidates "
                   "(99.95% vs B2 99.70% on SIM22-SIM25) and held-out test "
                   "not degraded (99.40% vs B2 97.84% on SIM26-SIM30, "
                   "evaluated once per candidate). Modifier 5->6 test "
                   "confusions 22 -> 1 (of 250 true modifier-5 samples); "
                   "6->5 unchanged at 1. B3 cross-dataset figures were "
                   "evaluated after adoption, for reporting only.",
            "b2_kept_as": "pen-styles-only ablation in all tables"},
        "script": "scripts/q3_modifier56_experiments.py"}
    args.results_dir.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(metrics_path, "w"), indent=2)

    # ---- regenerate aggregate figures including B3 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 15,
                         "axes.labelsize": 13, "xtick.labelsize": 11,
                         "ytick.labelsize": 11, "legend.fontsize": 11})
    names = ["A1 Kaggle\nprinted", "A2 font\nprinted", "B synth-\ntrained",
             "B2 pen-styles\ntrained", "B3 combined\nsynthetic"]
    keys = ["A1_kaggle_printed_reproduction", "A2_font_printed",
            "B_synth_trained", "B2_penstyles_trained",
            "B3_combined_synth_trained"]
    table = d["accuracy_table_dataset_x_model"]
    datasets = [("pen_styles_test_SIM26_30", "Pen-styles test\nSIM26-30 (n=2,500)"),
                ("syn026_030_test", "Our synthetic test\nSYN026-030 (n=2,500)"),
                ("syn031_035_unseen", "Our unseen\nSYN031-035 (n=2,500)")]
    fig, ax = plt.subplots(figsize=(11, 5.2))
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
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.42), framealpha=0.95)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for dest_dir in [args.results_dir]:
        fig.savefig(os.path.join(dest_dir, "q3_penstyles_model_comparison.png"),
                    dpi=150)
    plt.close(fig)

    test_profs = ["SIM26", "SIM27", "SIM28", "SIM29", "SIM30"]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    xpos = np.arange(len(test_profs))
    for j, k in enumerate(keys):
        vals = [ev[k]["profile_wise_pair_acc"][p] * 100 for p in test_profs]
        ax.bar(xpos + (j - 2) * 0.16, vals, 0.16,
               label=names[j].replace("\n", " "),
               color=[LIGHT, MID, NAVY, GREY, TEAL][j])
    ax.set_xticks(xpos); ax.set_xticklabels(test_profs)
    ax.set_xlabel("Held-out pen-styles test profile (500 samples each)")
    ax.set_ylabel("Pair accuracy %"); ax.set_ylim(0, 108)
    ax.set_title("Pen-styles profile-wise accuracy (virtual profiles, not people)")
    ax.legend(ncol=2, loc="lower left"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for dest_dir in [args.results_dir]:
        fig.savefig(os.path.join(dest_dir, "q3_penstyles_profile_accuracy.png"),
                    dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(14, 4.6), sharex=True)
    for ax, k, nm in zip(axes, keys, names):
        top = ev[k]["top_confused"][:8][::-1]
        ax.barh([f"{t['true']}->{t['pred']}" for t in top],
                [t["count"] for t in top], color=TEAL)
        ax.set_title(nm, fontsize=12); ax.grid(axis="x", alpha=0.3)
    axes[0].set_ylabel("True -> predicted pair")
    fig.suptitle("Top confusions on pen-styles test (counts, n=2,500)", fontsize=15)
    fig.tight_layout()
    for dest_dir in [args.results_dir]:
        fig.savefig(os.path.join(dest_dir, "q3_penstyles_top_confusions.png"),
                    dpi=150)
    plt.close(fig)
    print("integrated B3; before copy:", before_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
