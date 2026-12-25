# Dataset card — handwritten Gole glyphs (Q3)

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

## Summary

This repository is about recognising **handwritten** Gole glyphs. It
contains two very different things, and they must never be conflated:

1. A **synthetic handwriting-style dataset** that exists now:
   30 synthetic style profiles × 100 Gole pairs × 5 variations =
   15,000 samples, generated in software by
   `scripts/gen_handwriting.py`.
2. A **genuine volunteer collection** that has **not happened**:
   the collection app (`app/`), protocol (`docs/collection_protocol.md`),
   and consent form (`docs/consent_form.md`) are prepared instruments.
   **Genuine writers so far: 0. Genuine handwritten samples: 0.**

No number in this repository may be described as volunteer data, human
handwriting performance, or writer-independent human evaluation until
collection has actually been run under the protocol and the counts
recorded. The synthetic profiles are a stand-in that lets the pipeline,
splits, and model comparison be built and tested honestly in the
meantime — they are not evidence about how people write.

## Synthetic dataset (what exists)

- **Profiles:** 30 synthetic style profiles, `SYN001`–`SYN030`. Each
  profile is a fixed, reproducible set of image-transform parameters
  (slant, stroke thickness via dilate/erode, scale x/y, rotation,
  elastic deformation strength, ink intensity, baseline shift, ink-gap
  probability, edge roughness), recorded in
  `data/handwriting_style_configs.json` when generated. A profile is
  **not** a person and must not be called a writer.
- **Samples:** every profile × every pair `00`–`99` × 5 variations =
  15,000 samples, perfectly class-balanced by construction. Per sample,
  small jitter around the profile parameters plus a fresh elastic field
  seeded per profile+pair+variation.
- **Base glyphs:** rendered with the official GoleStandard PUA font
  (`chr(0xE441 + pair)`, npm `@esetu-solutions/gole-number-system-fonts`,
  unmodified), then transformed. No glyph shapes were hand-drawn or
  AI-generated, and no Kaggle dataset images are in this dataset.
- **Format:** `data/handwriting_synth.npz` (`X` float32 32x32x1 in
  [0, 1], ink = 1, normalised by `src/common.py:normalise_glyph`;
  `y` pair label 0–99; `profile` index 0–29) plus
  `data/handwriting_synth.csv` (`sample_id, profile, pair, main,
  modifier, split`). Generated files live under `data/`, which is
  gitignored; regenerate them with the script (below) rather than
  committing them.
- **Quality control:** a sample whose ink fraction falls outside
  [0.02, 0.45] is rejected and regenerated with a new attempt seed
  (bounded attempts, then the script fails loudly). Rejection counts
  and dataset statistics are written to
  `results/handwriting_dataset_stats.json` at generation time — read
  them from there, not from this card.
- **Seed:** 20261225 (`src/common.py:SEED`), with per-sample seed
  sequences, so regeneration is deterministic given the same font file
  and library versions.

## Splits (synthetic)

Split **by profile**, so no synthetic style appears in more than one
split — the synthetic analogue of writer-independent evaluation:

| Split | Profiles | Profile count | Samples |
|---|---|---|---|
| Train | SYN001–SYN021 | 21 | 10,500 |
| Validation | SYN022–SYN025 | 4 | 2,000 |
| Test | SYN026–SYN030 | 5 | 2,500 |

`scripts/train_q3.py` compares printed-only recognisers against one
fine-tuned on the synthetic train profiles, evaluating on the held-out
synthetic test profiles. That measures transfer to *unseen synthetic
styles*, which is a weaker and different claim than transfer to unseen
human writers.

## Genuine collection (what does not exist yet)

- **Target:** 30 volunteers, minimum viable 10 (below 10, report as a
  pilot only). Each volunteer copies 40 glyphs in the offline web app,
  with main/modifier digits balanced by construction; see
  `docs/collection_protocol.md`.
- **Consent and privacy:** informed consent before drawing, voluntary,
  anonymous writer ID, no names or device data, withdrawal by quoting
  the writer ID, DPDP Act 2023 principles; see `docs/consent_form.md`.
  The consent form still has bracketed items (contact channel, licence
  confirmation) the coordinator must complete **before** any real
  collection.
- **Status:** 0 volunteers, 0 samples, nobody has consented under the
  form. When collection happens, this card must be updated with the
  real writer count, sample count, date range, split assignment by
  writer, and any exclusions — and synthetic and genuine data must be
  reported as separate datasets, never pooled silently.

## Licence and restrictions

- **Code** in this repository: MIT (see `LICENSE`).
- **Gole symbol artwork and fonts:** governed by the Gole Number System
  Community Licence v1.0
  (https://www.esetu.in/gole-number-system/licence). The font file is
  not bundled here; it is fetched via npm
  (`@gole-number-system/gole-core`, which depends on
  `@esetu-solutions/gole-number-system-fonts`) or
  `scripts/download_fonts.py`, and must be kept unmodified with the
  attribution line above. The reference glyph PNGs in `app/reference/`
  are unmodified renders kept with their attribution file
  (`app/reference/ATTRIBUTION.md`); the synthetic samples are
  transformed renders, so redistributing the generated dataset is
  subject to the Community Licence's non-commercial and integrity
  conditions — when in doubt, redistribute the generation script and
  seed instead of the samples.
- **Future volunteer data:** the consent form proposes release under
  Creative Commons Attribution 4.0 (CC BY 4.0), to be confirmed by the
  coordinator before collection. Until then, no licence is granted
  over volunteer data because none exists.
- **Kaggle Gole Numerals dataset** (used elsewhere in this project for
  printed-glyph training): Kaggle licence "Other (specified in
  description)" with an empty description when checked, and a Gole
  Community Licence inside the zip. It is **not** redistributed in this
  repository; `scripts/download_dataset.py` fetches it under the user's
  own Kaggle account. Do not re-upload it or crops of it.

## Ethics

- Synthetic profiles cannot consent and need no ethics approval, but
  presenting them as human data would be fabrication; the labelling
  rules in this card exist to prevent that.
- Genuine collection involves people, so: consent first, minimum data,
  anonymity by design, no per-person demographics, voluntary
  participation with withdrawal, adults consenting for themselves
  (minors only with parent/guardian agreement), and no incentive tied
  to handwriting "quality". Handwriting can be identifying; that is why
  writer IDs are random, names are never recorded against them, and
  only glyph crops (not free text) are collected.
- A recogniser trained only on synthetic styles may fail unevenly on
  real writers (different pens, scripts backgrounds, motor abilities).
  Do not deploy it for consequential decisions about people, and do
  not use handwriting samples for writer identification — that is
  outside the consented purpose.

## Intended and prohibited use

Intended:

- Benchmarking printed-to-handwritten transfer for Gole glyph
  recognition, with profile-/writer-independent splits.
- Developing and testing the collection app, preprocessing, and
  training pipeline before genuine data exists.
- Glyph-design feedback (which pairs confuse, main vs modifier errors)
  as hypotheses to check against genuine data — see
  `docs/glyph_design_feedback.md`.

Prohibited:

- Describing synthetic profiles or results as human/volunteer data.
- Writer identification, handwriting forensics, or any per-person
  inference.
- Commercial use of the Gole artwork/fonts or generated samples
  outside the Community Licence terms.
- Redistributing the Kaggle dataset or the font file from this repo.
- Training on the synthetic test profiles and then reporting them as
  held out.

## Reproducibility

```bash
# from the repository root, after README setup
npm install @gole-number-system/gole-core   # official fonts via dependency
python scripts/gen_handwriting.py           # data/ + results/ stats + figures
python scripts/train_q3.py                  # model comparison -> results/
python tests/test_core.py                   # core tests, no TensorFlow needed
```

Determinism: fixed seed (20261225) and per-sample seed sequences;
profile parameters are written to `data/handwriting_style_configs.json`.
Exact pixel reproduction also depends on the font file version and
OpenCV/Pillow/NumPy versions — record them with any reported result.
The font path can be pinned with the `GOLE_PUA_TTF` environment
variable.

## AI assistance disclosure

This dataset card, the generation code, and the collection instruments
were prepared with AI assistance as part of the eSetu Gole ML
assessment. The synthetic samples are programmatic transforms of
official-font glyphs, not AI-generated handwriting and not human data.

## Pen-styles virtual writer profiles (V2 addition, 2026-12-25)

User-provided simulated pen-style dataset: 30 distinct virtual writer
profiles (SIM01-SIM30), 15,000 samples, writer-independent split
(train 10,500 / validation 2,000 / test 2,500). Synthetic provenance,
zero human participants; genuine writers remain 0 and the collection
app is ready for real volunteers. Verification, licence decision
(dataset/sheets/sample images not redistributed — aggregate results
only), preprocessing, profile-wise results and confusion analysis:
`docs/pen_styles_virtual_writers.md` and
`results/q3_penstyles_metrics.json`. B2 (pen-styles-trained, Model B
recipe) held-out test accuracy 97.84% on SIM26-SIM30. Adopted Model
B3 (B2 recipe on pen-styles train SIM01-SIM21 + our SYN001-SYN021
train profiles, validation SIM22-SIM25; selected on validation among
six modifier-5/6 candidates) held-out test accuracy 99.40% on
SIM26-SIM30, modifier 5->6 confusions 22 -> 1.
