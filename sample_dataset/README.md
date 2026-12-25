# Synthetic writing study

[Ten reference images](reference/) show printed pairs 00, 11, …, 99. The [collection screen](q3_draw_reference_canvas.png) and [consent screen](q3_consent.png) show the workflow. No human volunteers contributed data.

![Collection interface](q3_draw_reference_canvas.png)

The original generator covers 30 simulated profiles × 100 pairs × 5 repetitions, with 150 images per class. Review the [statistics](handwriting_dataset_stats.json), [profile settings](handwriting_style_configs.json), [confusion chart](q3_confusion.png) and [model-specific errors](q3_v2_confusion_analysis.json). The separate supplementary pen-style dataset is excluded.

After the documented npm and Python installation, run `python scripts/make_reference_glyphs.py` before tests or opening the app. Run `python scripts/gen_handwriting.py` to regenerate the original synthetic family. See the [dataset card](../docs/dataset_card.md) for split details and limits.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

Copyright © 2026 eSetu Solutions Private Limited. [Community Licence](Gole_Licence.md) · [Kaggle source](https://www.kaggle.com/datasets/revelly/gole-numerals-dataset)
