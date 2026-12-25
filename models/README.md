# Models

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

- `gole_two_head_fontonly.keras` — Model A2, font-printed baseline:
  our own trained weights for the two-head CNN (`src/model.py`,
  width 1.0) trained only on font-rendered glyphs (official
  GoleStandard PUA font, unmodified; train split of the generated
  font-glyph set, Adam 1e-3, batch 128, <=30 epochs, early stopping
  on validation loss). Copied into this repo unchanged from the
  assessment workspace models directory so every script that loads
  it works from a clean clone; it is the fine-tuning starting point
  for Models B, B2 and B3. SHA-256:
  7e16030529183cbdf768aeba1ddc650c43496103d1da3cd542addff7b574e0b2.
- `gole_handwriting_synth.keras` — Model B, fine-tuned from the
  font-printed model on our synthetic writer profiles SYN001-SYN021.
- `gole_q3_a1_kaggle_printed.keras` — Model A1 V2 reproduction weights
  (Kaggle printed-only recipe retrained; V1 weights were not saved).
- `gole_q3_b2_penstyles.keras` — Model B2, our own trained weights:
  exact Model B recipe (fine-tune font-printed A2 clone, Adam 3e-4,
  batch 128, <=14 epochs, early stopping on validation loss) trained on
  the user-provided simulated pen-style dataset's train writer profiles
  SIM01-SIM21 (10,500 samples), validation SIM22-SIM25, held-out test
  SIM26-SIM30 pair accuracy 97.84%. Training-data provenance: synthetic
  virtual writer profiles, zero human participants. The pen-styles
  dataset itself is not redistributed in this repo (see
  `docs/pen_styles_virtual_writers.md` licence decision).
- `gole_q3_b3_combined_synth.keras` — Model B3 (adopted), our own
  trained weights: B2 recipe (fine-tune font-printed A2 clone, Adam
  3e-4, batch 128, <=14 epochs, early stopping on validation loss)
  trained on pen-styles train profiles SIM01-SIM21 (10,500) plus our
  synthetic SYN001-SYN021 train profiles (10,500), validation
  pen-styles SIM22-SIM25 (99.95%), held-out test SIM26-SIM30 pair
  accuracy 99.40% (modifier 5->6 confusions 1 of 250, vs B2's 22).
  Selected on validation among six modifier-5/6 candidates; test
  evaluated once per candidate. Training-data provenance: synthetic
  virtual writer profiles only, zero human participants. The
  pen-styles dataset itself is not redistributed in this repo.
