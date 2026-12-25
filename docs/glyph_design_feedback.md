# Glyph design feedback — handwritten Gole (Q3)

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

## Data source and scope

Every claim below comes from measured model errors on **synthetic**
handwriting-style profiles (SYN026–SYN030 held out, n=2,500), generated
by transforming official GoleStandard glyphs. Genuine writers: **0**.
This is evidence about which glyph distinctions are fragile under
slant, stroke-width, elastic deformation, ink gaps and roughness — a
useful proxy for handwriting robustness, not a substitute for studying
real writers. Numbers: `results/q3_metrics.json`, confusion matrices in
`results/q3_confusion.png`.

## Overall confusion summary

A model trained only on printed font glyphs (Model A2) reaches 88.00%
pair accuracy on held-out synthetic handwriting styles; training on
synthetic styles (Model B) reaches 98.92% (27 errors / 2,500). A model
trained only on the small Kaggle printed-photo glyph set (A1) reaches
48.48%, showing that printed-photo training alone does not transfer to
handwriting-like variation.

## Main-symbol vs modifier errors

Model A2: main (tens) accuracy 92.96%, modifier (units) 94.08% — the
main symbol is slightly more fragile under style deformation than the
modifier. Model B: main 99.40%, modifier 99.52%. In Model A1 the gap is
larger (main 61.40%, modifier 69.52%), consistent with the main symbol
carrying more stroke structure that deformation can distort.

## Most confused pairs

Model A2's most frequent confusions (held-out synthetic profiles):
91→01 and 61→01 (5 each), 15→16, 24→21, 36→30 (4 each). The 91/61→01
pattern suggests that when the main symbol's distinguishing strokes are
thinned, slanted or broken by ink gaps, high main digits collapse
toward the simpler main-0 form. Modifier confusions 15→16 and 36→30
suggest neighbouring modifier marks are the next most fragile
distinction. Model B's residual errors are singletons (e.g. 01→81,
02→00, 05→03, 24→21); worst classes are 91 and 98 at 92% (23/25).

## Stroke, slant, and deformation observations

- Ink gaps and edge roughness hurt thin distinguishing strokes first;
  confusions are mostly "complex glyph read as simpler glyph".
- Slant shifts the modifier relative to the main symbol, which the
  printed-only model has never seen; style training removes most of
  this failure.
- Baseline shift and overall scale are largely normalised away by
  ink-bounding-box cropping and cause few errors.

## What this suggests about glyph design

1. Main symbols for 9 and 6 appear closest to 0 under deformation;
   teaching material should emphasise the strokes that distinguish
   them, and writers should be shown 01/61/91 side by side.
2. Modifier marks for adjacent units (5/6, 0/6) need clear size and
   position guidance; small or faint modifiers are misread.
3. Because one glyph carries two digits, a single fragile stroke costs
   a whole pair; handwriting guidance should stress completing the
   main symbol before adding the modifier.

## Recommendations

- Collect genuine writer data with the included app/protocol before
  changing any glyph design; validate the 91/61→01 hypothesis on real
  handwriting.
- In teaching sheets, present confusable triples (01/61/91, 15/16,
  30/36) together with stroke-order guidance.
- For recognisers, train with style augmentation (as in Model B) and
  use check-digit validation / confidence rejection for low-confidence
  pairs.

## Evidence still needed from genuine writers

Real pen dynamics, stroke order, how people form unfamiliar glyphs,
left-handed writers, writing speed effects, and whether the synthetic
confusion patterns occur in humans at all. The collection app,
protocol (`docs/collection_protocol.md`) and consent form
(`docs/consent_form.md`) are ready for a 30-writer study.

## AI assistance disclosure

This document was drafted with AI assistance from measured experiment
outputs; all numbers are traceable to `results/q3_metrics.json`.
