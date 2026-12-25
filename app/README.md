# Q3 collection UI — handwritten Gole glyphs

Anonymous, consent-based collection instrument for genuine handwritten
Gole glyphs. Vanilla HTML/CSS/JS, fully offline (no CDN, no web fonts,
no network calls at all).

> **Status: prepared instrument, not yet run.** Genuine collection has
> **not** happened yet — **0 volunteers** have used this app and no
> handwritten dataset exists from it. Before any real use, the
> coordinator must add the reference glyph images, confirm the dataset
> licence and withdrawal contact channel, and follow
> `../docs/collection_protocol.md` and `../docs/consent_form.md`.

## Run locally

From this `app/` directory:

```bash
python3 -m http.server 8000
# then open http://127.0.0.1:8000/
```

(A static server is recommended over `file://` so the reference images
load reliably. The app itself makes no other requests.)

## Flow

1. **Purpose & informed consent** — voluntary participation, anonymous ID
   only, drawings-only collection, CC BY 4.0 intended dataset licence,
   withdrawal procedure, and DPDP Act 2023 principles. The start button
   stays disabled until the consent checkbox is ticked. An optional
   anonymous writer ID can be entered (e.g. one issued by the
   coordinator); otherwise a random `W-XXXXXX` ID is generated.
2. **Drawing** — 40 assigned pairs, generated client-side and
   deterministically from the writer ID: every main digit 0–9 and every
   modifier digit 0–9 appears exactly 4 times and all 40 pairs are
   distinct. Each screen shows the decimal pair, the reference glyph
   image, and a touch/mouse/stylus canvas (Pointer Events) with undo,
   clear, save-&-next, and a progress indicator (`7 / 40`). Empty or
   near-empty canvases are rejected (minimum 10 stroke points and a
   minimum drawn size). "Finish early" exports a partial set.
3. **Finish / export** — downloads one JSON file,
   `gole-handwriting-<writer_id>.json`. Nothing is uploaded; the
   volunteer hands the file to the coordinator themselves.

## Reference images (coordinator to add)

Place one PNG per decimal pair at `app/reference/<pair>.png` for all
100 pairs (`00.png` … `99.png`), rendered from an authorised glyph
source. Until an image exists, the UI shows honest fallback text asking
the volunteer to copy from the coordinator's printed reference sheet and
not to guess the shape. Collection should not start until the reference
images (or printed sheets) are in place.

## Export data format

```json
{
  "schema_version": 1,
  "writer_id": "W-7F3K9Q",
  "consent_timestamp": "2026-12-25T05:30:00.000Z",
  "consent_version": "1.0",
  "planned_samples": 40,
  "completed_samples": 40,
  "samples": [
    {
      "pair": "42",
      "main": 4,
      "modifier": 2,
      "png_base64": "<raw base64 PNG, 640x640, white background>",
      "strokes": [[[0.21, 0.18], [0.24, 0.30]], [[0.55, 0.20], [0.58, 0.44]]]
    }
  ]
}
```

- `pair` is the two-digit decimal pair as a string (leading zero kept);
  `main` and `modifier` are its digits as integers.
- `png_base64` is raw base64 with **no** `data:` prefix; decode to get a
  640×640 PNG (dark strokes on white).
- `strokes` is an array of strokes; each stroke is an array of `[x, y]`
  points normalised to 0..1 across the square canvas, in drawing order.
- The example above illustrates the *shape* only; it is not real data.

## Privacy notes

- Collects **no** name, email, phone, signature, location, or device
  information (no user-agent, no fingerprinting, no analytics).
- No network requests except loading this page's own static files and
  the reference images from the same local server.
- The writer ID is the only link to a volunteer's samples and is the key
  for withdrawal; volunteers are told to keep it private.
- Data handling after export (storage, writer-independent splits,
  withdrawal, retention) is specified in
  `../docs/collection_protocol.md`.

## Attribution & disclosure

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

This collection interface was built with AI assistance as part of the
eSetu Gole ML assessment.
