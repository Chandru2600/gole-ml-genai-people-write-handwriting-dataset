# Q3 V2 corrected comparison and analysis

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

**Genuine writers: 0.** SYN001–SYN030 are synthetic style profiles, NOT human volunteers. Test = held-out synthetic profiles SYN026–SYN030, n=2,500 (25/class).

A2/B are the saved V1 weights re-evaluated; A1 was not saved in V1 and was retrained in V2 with the exact V1 recipe, so its V2 numbers are a reproduction run and may differ slightly from the V1 record. Attribution of confusions to models is per-model below; A2 confusions must not be described as generic 'printed-only' confusions.

## Verified V1 record (results/q3_metrics.json)

| Model | Pair acc | Main | Modifier | Top confusions (V1) |
|---|---|---|---|---|
| A1 Kaggle printed-only | 48.48% | 61.40% | 69.52% | 26→29:15, 41→11:15, 71→11:15, 28→29:14, 44→19:13 |
| A2 font printed | 88.00% | 92.96% | 94.08% | 91→01:5, 61→01:5, 15→16:4, 24→21:4, 36→30:4 |
| B synthetic-handwriting | 98.92% | 99.40% | 99.52% | 01→81:1, 02→00:1, 05→03:1, 12→14:1, 24→21:1 |

**Correction:** the 91→01 / 61→01 / 15→16 / 24→21 / 36→30 confusions belong to **A2 (font printed)** specifically. A1's confusions are different and far larger (26→29, 41→11, 71→11 …). Describing A2's list as generic 'printed-only' confusions was ambiguous and is corrected here and in `docs/glyph_design_feedback.md`.

## V2 per-model confusion analysis (re-evaluated)

| Model | Pair acc | Errors | Main-only | Modifier-only | Both wrong | Mean conf | Conf correct | Conf wrong | ECE |
|---|---|---|---|---|---|---|---|---|---|
| A1 Kaggle printed-only | 49.68% | 1258 | 529 | 305 | 424 | 0.648 | 0.751 | 0.547 | 0.180 |
| A2 font printed | 88.00% | 300 | 152 | 124 | 24 | 0.961 | 0.979 | 0.826 | 0.081 |
| B synthetic-handwriting trained | 98.92% | 27 | 15 | 12 | 0 | 0.988 | 0.991 | 0.756 | 0.006 |

### A1 Kaggle printed-only

- Top confusions: 41→11:15, 71→11:15, 26→29:14, 28→29:13, 44→19:12, 51→11:12, 79→19:11, 61→11:10, 97→27:10, 00→20:9
- Worst classes: 44:0%, 05:16%, 00:20%, 74:20%, 93:20%
- Profile-wise pair acc: SYN022 69.6% (val), SYN023 62.8% (val), SYN024 44.8% (val), SYN025 89.2% (val), SYN026 77.4% (tes), SYN027 4.6% (tes), SYN028 43.2% (tes), SYN029 93.2% (tes), SYN030 30.0% (tes)

### A2 font printed

- Top confusions: 91→01:5, 61→01:5, 15→16:4, 24→21:4, 36→30:4, 48→68:4, 95→90:4, 60→00:4, 66→06:4, 05→00:3
- Worst classes: 24:68%, 29:76%, 68:76%, 05:80%, 20:80%
- Profile-wise pair acc: SYN022 93.0% (val), SYN023 81.6% (val), SYN024 73.4% (val), SYN025 98.4% (val), SYN026 100.0% (tes), SYN027 61.0% (tes), SYN028 99.4% (tes), SYN029 94.6% (tes), SYN030 85.0% (tes)

### B synthetic-handwriting trained

- Top confusions: 01→81:1, 02→00:1, 05→03:1, 12→14:1, 24→21:1, 28→23:1, 29→22:1, 34→31:1, 35→33:1, 39→32:1
- Worst classes: 91:92%, 98:92%, 00:96%, 01:96%, 02:96%
- Profile-wise pair acc: SYN022 100.0% (val), SYN023 99.8% (val), SYN024 98.2% (val), SYN025 100.0% (val), SYN026 100.0% (tes), SYN027 95.4% (tes), SYN028 99.6% (tes), SYN029 100.0% (tes), SYN030 99.6% (tes)

## Why A1 (Kaggle-only) reaches only ~48%

| Model | Synth test | Font test | Kaggle train | Kaggle val | Kaggle test |
|---|---|---|---|---|---|
| A1 Kaggle printed-only | 49.68% | 70.10% | 100.00% | 98.77% | 99.22% |
| A2 font printed | 88.00% | 100.00% | 98.45% | 98.36% | 99.22% |
| B synthetic-handwriting trained | 98.92% | 96.40% | 97.52% | 97.13% | 98.05% |

Established (measured):
- Training-set size/diversity: A1 saw 323
  unique glyphs (x25 shift/noise copies = 8075),
  vs A2's 33,600 font glyphs (336/pair) and B's
  10,500 synthetic samples. A1 augmentation has no slant/elastic/stroke-width/
  ink-gap variation, so handwriting-style deformation is unseen.
- Class coverage: Kaggle train per-pair counts min 0,
  median 3, max 11;
  45 pairs have <=2 examples and pairs
  44, 87 have **zero** training examples
  (A1 V1 accuracy on 44 was 0%). Main-digit counts are skewed
  ([62, 35, 27, 24, 32, 26, 31, 37, 27, 22], main-0 inflated by zero-padding).
  Correlation(train count, A1 per-class acc) = 0.13
  (V1) — coverage explains part, not all, of the per-class pattern.
- Domain/ink shift: ink fraction (>0.5) Kaggle train
  0.181 vs synthetic test
  0.096 vs font train
  0.114; pixel mean Kaggle
  0.267 vs synthetic test
  0.092. Kaggle glyphs are much bolder/
  darker after normalisation than the synthetic test glyphs.
- Capacity confound: A1 params 6,116
  (width 0.5) vs A2/B 19,700 (width 1.0).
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

## Leakage / integrity checks (measured)

- Exact duplicates (SHA-256 of float32 pixels): 0 groups; uint8-quantised: 0 groups.
- Profile overlap across splits: {'train_vs_validation': [], 'train_vs_test': [], 'validation_vs_test': []} (empty = none).
- Identical style configs: 0 exact duplicates; closest cross-split standardised parameter distances: train_vs_test 2.44 (SYN013/SYN030), train_vs_validation 3.14 (SYN014/SYN025), validation_vs_test 3.23 (SYN024/SYN030).
- Near-duplicates train_vs_test: 26,250,000 pairs, 16x16 pHash Hamming <=10/256: 4257, <=20: 74105; per-sample min Hamming median 12.
- Near-duplicates train_vs_validation: 21,000,000 pairs, 16x16 pHash Hamming <=10/256: 2479, <=20: 52425; per-sample min Hamming median 12.
- Near-duplicates validation_vs_test: 5,000,000 pairs, 16x16 pHash Hamming <=10/256: 341, <=20: 14311; per-sample min Hamming median 23.
- Pixel cosine test->train nearest neighbour: max 0.9851, median 0.9005, >0.99: 0, >0.98: 7 of 2,500 — no near-copy of a training image in test at the 0.99 level.
- Labels: CSV/NPZ mismatches 0/15,000; per-class 150-150, per profile-class 5-5; ink fraction 0.021-0.279, 0 outside [0.02,0.45]; template-match agreement vs printed references: synthetic test 55.2%, synthetic train 64.7%, Kaggle test 92.2% (sanity check only).

Figures: q3_v2_glyph_examples.png, q3_v2_profile_accuracy.png, q3_v2_per_class.png, q3_v2_confidence.png, q3_v2_success_examples.png, q3_v2_failure_examples.png, q3_v2_kaggle_gap.png. JSON: q3_v2_confusion_analysis.json, q3_v2_kaggle_gap.json, q3_v2_leakage_checks.json.

AI assistance disclosure: drafted with AI assistance from measured outputs of scripts/q3_v2_analysis.py.
