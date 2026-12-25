# Q3 V2 pen-styles virtual writers: verification, evaluation, B2/B3

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

**30 distinct virtual writer profiles (SIM01–SIM30), 15,000 samples,
writer-independent split, profile-wise results and confusion analysis
below. Provenance: user-provided simulated/synthetic pen-style dataset —
not human-written, zero human participants, genuine writers = 0.** The
collection app (`app/`) remains ready for real volunteers; no volunteer
data exists yet. Full measured data: `results/q3_penstyles_metrics.json`.
Script: `scripts/q3_penstyles.py` (repo copy; assessment copy in
`scripts/q3_penstyles.py`).

## Independent verification (measured)

- Manifest 15,000 rows, 0 missing files, 0 filename/manifest mismatches,
  0 profile/split mismatches vs `profiles.json`; `source=synthetic` for
  all 15,000 rows.
- Splits are writer-profile-independent: train SIM01–SIM21 (10,500),
  validation SIM22–SIM25 (2,000), test SIM26–SIM30 (2,500); profile
  overlap across splits: none. Each profile: 500 samples = 100 pairs ×
  5 repetitions. Per-class counts: train 105, validation 20, test 25.
- All 15,000 images are 64×64, mode L (grayscale); pixel range 34–255,
  corner-pixel mean 255.0 (dark ink on white).
- Exact duplicates: 0 duplicate groups by file-bytes SHA-256 and by
  pixel-array SHA-256 (15,000 unique each) — independently confirms the
  dataset's distinct-pixel-arrays claim.
- Near-duplicates across splits (16×16 DCT pHash, Hamming/256):
  test-vs-train 26.25M pairs, 0 pairs ≤10, 1 pair ≤20, per-sample
  minimum-Hamming median 56; validation-vs-train 21M pairs, 0 ≤10,
  3 ≤20, median 48; test-vs-validation 5M pairs, 0 ≤10, 0 ≤20,
  median 62. No near-copy leakage across splits at these thresholds.
- Ink fraction (pixels <160): mean 0.0648, std 0.0168, range
  0.0164–0.1340; by split train 0.0644 / validation 0.0622 / test
  0.0682. Normalised ink mean: 0.100 / 0.103 / 0.110.
- Style-parameter diversity (30 profiles, `profiles.json`): slant
  −0.30…0.43, angle −0.13…0.12, size 0.82…0.99, width 0.72…1.13, base
  −1.53…1.48, weight −1.51…2.03, wobble 1.21…2.66, shake 0.11…0.33,
  change 0.64…1.40, bow −2.68…1.84, sag −2.18…2.20; ink RGB means
  (30.5, 46.7, 89.0). No identical parameter profiles; closest pair
  standardised distance 1.70, median nearest-neighbour distance 2.66.
  Aggregate chart: `results/q3_penstyles_style_parameters.png`.
- Label spot-checks: internal contact sheet (6 profiles × 7 pairs,
  repetition 1; not redistributed, see licence) shows consistent glyph
  structure per pair across profiles with visible slant/weight
  variation, no blank or obviously mislabelled cells. Classifier label
  agreement: A2 train 60.34% / validation 72.10% / test 67.32%; B train
  89.34% / validation 96.50% / test 91.36% (agreement is bounded by
  model transfer, so this is a sanity check, not label proof).
- 30 profile sheets present in the zip; not copied into the repo
  (licence decision below).

## Licence decision

The zip's `Gole_Licence.md` is the Gole Number System Community Licence
v1.0. It licenses Gole Materials for non-commercial use with attribution
(cl. 2.1) and restricts redistribution of fonts/symbol artwork to
unmodified form with attribution and licence included (cl. 3,
integrity). It is not a dataset licence from the pen-styles dataset
creator, and the samples are transformed glyph renderings, so clear
permission to republish sample images/sheets to public GitHub is not
established. **Decision (conservative): the dataset, sheets and sample
images are not copied into the public repo and no sample-image figures
are published; only aggregate metrics/figures, this provenance
description, and our own trained B2/B3 weights (training-data provenance
noted in `models/README.md`) are included.** Failure examples are
therefore described as confusion counts, not shown as images.

## Preprocessing

64×64 grayscale, dark ink on white — same polarity `normalise_glyph`
expects, so no inversion. Shared `normalise_glyph`: ink bounding-box
crop (threshold <160, 12% pad), square pad, LANCZOS resize to 32×32,
invert to ink = 1 float32. Identical to A1/A2/B training preprocessing.

## Results on held-out pen-styles test writer profiles SIM26–SIM30 (n=2,500)

SIM26–SIM30 are unseen by A1, A2 and B; B2 trained only on SIM01–SIM21
with SIM22–SIM25 for model selection.

| Model | Pair acc | Main | Modifier | Errors | Mean conf | ECE |
|---|---|---|---|---|---|---|---|
| A1 Kaggle printed (V2 reproduction weights) | 47.04% | 61.28% | 68.28% | 1,324 | 0.725 | 0.255 |
| A2 font printed | 67.32% | 77.00% | 82.52% | 817 | 0.947 | 0.274 |
| B synthetic-trained (our SYN profiles) | 91.36% | 96.92% | 93.32% | 216 | 0.973 | 0.059 |
| B2 pen-styles-trained | 97.84% | 99.88% | 97.96% | 54 | 0.989 | 0.011 |
| **B3 combined synthetic (adopted, see below)** | **99.40%** | **99.96%** | **99.44%** | **15** | — | **0.002** |

Profile-wise pair accuracy (500 samples/profile):

| Profile | A1 | A2 | B | B2 | B3 |
|---|---|---|---|---|
| SIM26 | 9.0% | 17.6% | 61.8% | 97.8% | 98.0% |
| SIM27 | 70.8% | 96.4% | 100.0% | 99.6% | 99.8% |
| SIM28 | 77.8% | 96.8% | 100.0% | 99.8% | 100.0% |
| SIM29 | 55.2% | 72.6% | 99.8% | 93.0% | 99.8% |
| SIM30 | 22.4% | 53.2% | 95.2% | 99.0% | 99.4% |

SIM26 is by far the hardest held-out writer profile for every model not
trained on pen-styles data (B 61.8%, A2 17.6%, A1 9.0%); B2 reaches
97.8% on it. B2's weakest test profile is SIM29 (93.0%, 35 of its 54
errors). Error split (main-only / modifier-only / both): A1 531/356/437,
A2 380/242/195, B 49/139/28, B2 3/51/0, B3 1/14/0 — after pen-styles training the
main symbol is essentially solved (99.88%) and remaining errors are
modifier distinctions.

Top confusions on pen-styles test: A1 00→20 (14), 23→22 (13), 70→20
(13), 94→24 (13); A2 86→26 (9), 91→90 (9), 17→27 / 47→27 / 81→80 (8
each); B 21→20, 43→48, 53→55, 63→05, 65→05, 79→78 (4 each); B2 25→26
and 75→76 (4 each), 15→16, 35→36, 95→96 (3 each) — a systematic
modifier 5→6 pattern (also B2's cross-dataset top confusion). B2 worst
classes: 25 and 75 (84% each), 15/07/95 (88%). Chart:
`results/q3_penstyles_top_confusions.png`.

## B2 retrain

Exact Model B recipe on pen-styles data: fine-tune a clone of the A2
font-printed weights, Adam 3e-4, batch 128, max 14 epochs,
EarlyStopping on validation loss (patience 5, restore best weights).
Ran 14 epochs; best validation loss 0.0131 (epoch 12 weights restored).
Weights: `models/gole_q3_b2_penstyles.keras`.

## Modifier 5-vs-6 improvement attempts and Model B3 (adopted)

B2's residual errors were dominated by modifier 5->6 confusions
(22 of 54 test errors; 250 true modifier-5 test samples). Six
candidates were tried under a fixed protocol: training on the train
split only (SIM01-SIM21; targeted augmentation generated from train
samples only), validation SIM22-SIM25 for early stopping, calibration
and candidate selection, and the held-out test SIM26-SIM30 evaluated
once per candidate, never used for tuning. A candidate could replace
B2 only if validation pair accuracy improved over B2 (99.70%, 6/2,000
errors) and test accuracy was not degraded vs 97.84%. All profiles
are virtual/synthetic; genuine writers remain 0. Script:
`scripts/q3_modifier56_experiments.py`; full numbers in
`results/q3_penstyles_metrics.json` (`modifier_5_6_improvement_attempts`).

| Candidate | Validation SIM22-25 | Test SIM26-30 (once) | Test 5->6 / 6->5 |
|---|---|---|---|
| B2 baseline | 99.70% (6 err) | 97.84% (54 err) | 22 / 1 |
| CAL: B2 + class-5 logit bias -0.24 (validation grid) | 99.75% (5) | 97.88% (53) | 23 / 0 |
| CW: modifier class weights 3x for classes 5,6 | 99.75% (5) | 98.20% (45) | 14 / 0 |
| FOCAL: modifier focal loss gamma=2 | 99.50% (10) | 97.84% (54) | 23 / 1 |
| AUG: +2 augmented copies of train modifier-5/6 samples | 99.80% (4) | 99.04% (24) | 4 / 0 |
| LONG: 30 epochs, AdamW + cosine LR, label smoothing 0.05 | 99.70% (6) | 98.76% (31) | 12 / 1 |
| **COMBO: pen-styles train + SYN001-SYN021 train (adopted as B3)** | **99.95% (1)** | **99.40% (15)** | **1 / 1** |

Calibration note: the validation-optimal class-5 logit bias was
negative (-0.24), i.e. B2 slightly over-predicted modifier 5 on
validation; it did not reduce test 5->6 confusions (22 -> 23).
Temperature scaling on validation (best modifier NLL at T=0.7) cannot
change argmax predictions, so it was not adopted as a model change.
Focal loss did not improve validation; longer training matched but
did not improve validation, so neither was adopted despite LONG's
higher test figure (selecting on test would break the protocol).

**Adopted: Model B3** (`models/gole_q3_b3_combined_synth.keras`) —
the COMBO candidate, selected on validation (best of all candidates)
with test not degraded. B3 fine-tunes the A2 font-printed clone with
the B2 recipe on 21,000 synthetic samples: pen-styles train
SIM01-SIM21 plus our synthetic SYN001-SYN021 train profiles;
validation remained pen-styles SIM22-SIM25 only. B2 is kept in all
tables as the pen-styles-only ablation. B3 test profile-wise:
SIM26 98.0%, SIM27 99.8%, SIM28 100%, SIM29 99.8% (B2's weakest
profile, 93.0%), SIM30 99.4%. B3 residual errors: 15 (1 main-only /
14 modifier-only / 0 both), no confusion pair occurring more than
once. This is still synthetic-style evidence only — genuine writer
evidence is still needed.


## Cross-dataset comparison (kept separate from V1; numbers not merged)

| Model | Pen-styles test SIM26–30 | Our synthetic test SYN026–030 | Our unseen SYN031–035 |
|---|---|---|---|
| A1 Kaggle printed (reproduction) | 47.04% | 49.68% | 59.80% |
| A2 font printed | 67.32% | 88.00% | 84.80% |
| B synthetic-trained | 91.36% | 98.92% | 98.60% |
| B2 pen-styles-trained | 97.84% | 97.64% | 98.64% |
| **B3 combined synthetic (adopted)** | **99.40%** | **99.68%** | **99.92%** |

V1 record on SYN026–SYN030 remains A1 48.48% / A2 88.00% / B 98.92%
(`results/q3_metrics.json`, unchanged); A1's 49.68% here is the V2
reproduction-weights re-evaluation. Reading: printed-only models
transfer poorly to both synthetic writer-profile datasets; training on
either synthetic writer dataset transfers strongly to the other
(B→pen-styles 91.36%, B2→our synthetic 97.64%/98.64%), in-domain
writer-profile training is best on its own held-out profiles, and
training on both synthetic datasets (B3) is best on both held-out
sets (99.40% pen-styles, 99.68%/99.92% ours; B3 cross-dataset
figures evaluated after adoption, for reporting only). This is
evidence about synthetic style transfer only — genuine writer evidence
is still needed, and the collection app/protocol/consent form are ready
for a real 30-volunteer collection.

Figures (aggregate only): `q3_penstyles_model_comparison.png`,
`q3_penstyles_profile_accuracy.png`, `q3_penstyles_style_parameters.png`,
`q3_penstyles_top_confusions.png` in `results/`.

AI assistance disclosure: drafted with AI assistance from measured
outputs of `q3_penstyles.py`; all numbers traceable to
`results/q3_penstyles_metrics.json`.
