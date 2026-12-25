# Reference glyph attribution

The images `00.png` … `99.png` in this folder are the printed reference
glyphs shown by the handwriting collection app. Each one is rendered
**unmodified** from the official GoleStandard PUA font (digit pair *p* is
codepoint `chr(0xE441 + p)`) by `scripts/make_reference_glyphs.py`. No
glyph shape has been altered, hand-drawn, or AI-generated, and the font
file itself is not included in this repository.

**Attribution:** Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

**Copyright:** © 2026 eSetu Solutions Private Limited.

**Licence:** Gole Number System Community Licence v1.0 —
https://www.esetu.in/gole-number-system/licence

Under that licence, the Gole fonts and symbol artwork may be reproduced
and redistributed for Non-Commercial Use (and for Commercial Use below
the licence's turnover threshold) **only in unmodified form**, with the
attribution above and the licence included. These PNGs are kept in the
repository on that basis: unmodified glyph artwork, credited here, for a
non-commercial research/assessment collection app. If you reuse them,
keep this file (or equivalent attribution + licence notice) with them,
do not alter the glyph shapes, and do not suggest eSetu endorsement.

To regenerate them from the official font:

```
npm install @gole-number-system/gole-core
python3 scripts/make_reference_glyphs.py
```

(`@gole-number-system/gole-core` bundles
`@esetu-solutions/gole-number-system-fonts`; see the script docstring for
path options.)
