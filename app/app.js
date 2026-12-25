"use strict";
/* Gole Q3 handwriting collection — vanilla JS, fully offline.
 *
 * Privacy by construction: this page collects NO name, email, phone,
 * signature, location, or device information, and sends nothing over the
 * network. The only output is a JSON file the volunteer downloads and
 * hands to the coordinator themselves:
 *   { schema_version, writer_id, consent_timestamp, consent_version,
 *     planned_samples, completed_samples,
 *     samples: [{ pair, main, modifier, png_base64, strokes }] }
 * png_base64 is raw base64 (no data: prefix); strokes are arrays of
 * [x, y] points normalised to 0..1 across the square canvas.
 *
 * Assigned pairs: 40 per writer, generated deterministically from the
 * anonymous writer ID (same ID -> same sequence). Each main digit 0-9
 * and each modifier digit 0-9 appears exactly 4 times, and all 40 pairs
 * are distinct, so coverage is balanced for every writer.
 */

const TOTAL_SAMPLES = 40;
const MIN_TOTAL_POINTS = 10;
const MIN_BBOX_FRACTION = 0.03; // drawing must span >=3% of canvas in some axis
const CONSENT_VERSION = "1.0";

/* ---------- deterministic, balanced pair sequence (pure) ---------- */

function hashSeed(str) {
  // xmur3-style string hash -> 32-bit seed.
  let h = 1779033703 ^ str.length;
  for (let i = 0; i < str.length; i++) {
    h = Math.imul(h ^ str.charCodeAt(i), 3432918353);
    h = (h << 13) | (h >>> 19);
  }
  h = Math.imul(h ^ (h >>> 16), 2246822507);
  h = Math.imul(h ^ (h >>> 13), 3266489909);
  return (h ^= h >>> 16) >>> 0;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffled(values, rng) {
  const arr = values.slice();
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
  }
  return arr;
}

function generateSequence(writerId, total) {
  const count = total || TOTAL_SAMPLES;
  const rng = mulberry32(hashSeed("gole-q3:" + writerId));
  // Balanced by construction: build `rounds` blocks of 10 pairs. Each
  // block is a permutation matching every main digit 0-9 to a distinct
  // modifier digit 0-9, chosen (seeded backtracking) to avoid repeating
  // any pair from earlier blocks. For 40 samples that is 4 blocks, so
  // each main and each modifier digit appears exactly 4 times and all
  // 40 pairs are distinct — for every writer ID, not just most.
  const rounds = Math.max(1, Math.round(count / 10));
  const used = new Set();
  const pairs = [];

  for (let round = 0; round < rounds; round++) {
    const mains = shuffled([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], rng);
    const assignment = new Array(10).fill(-1); // main -> modifier
    const takenModifier = new Array(10).fill(false);

    function place(row) {
      if (row === 10) return true;
      const main = mains[row];
      const candidates = shuffled([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], rng);
      for (const modifier of candidates) {
        if (takenModifier[modifier]) continue;
        if (used.has(main * 10 + modifier)) continue;
        assignment[main] = modifier;
        takenModifier[modifier] = true;
        if (place(row + 1)) return true;
        assignment[main] = -1;
        takenModifier[modifier] = false;
      }
      return false;
    }

    if (!place(0)) {
      // Unreachable for rounds <= 10 (a perfect matching always exists
      // in the remaining bipartite graph), but fail loudly, not silently.
      throw new Error("could not build a balanced pair sequence");
    }
    for (let main = 0; main <= 9; main++) {
      const modifier = assignment[main];
      used.add(main * 10 + modifier);
      pairs.push({
        main: main,
        modifier: modifier,
        pair: String(main) + String(modifier),
      });
    }
  }

  // Shuffle presentation order so blocks are not obvious and order
  // effects are spread across digits.
  return shuffled(pairs, rng).slice(0, count);
}

function validateStrokes(strokes) {
  if (!strokes || strokes.length === 0) {
    return "The drawing box is empty. Please draw the glyph first.";
  }
  let points = 0;
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  strokes.forEach((stroke) => {
    points += stroke.length;
    stroke.forEach((p) => {
      if (p[0] < minX) minX = p[0];
      if (p[0] > maxX) maxX = p[0];
      if (p[1] < minY) minY = p[1];
      if (p[1] > maxY) maxY = p[1];
    });
  });
  if (points < MIN_TOTAL_POINTS) {
    return "That drawing is too small to use (only " + points +
           " points). Please draw the full glyph.";
  }
  if (Math.max(maxX - minX, maxY - minY) < MIN_BBOX_FRACTION) {
    return "That drawing is too small to use. Please draw the glyph " +
           "larger, filling more of the box.";
  }
  return null; // valid
}

/* Exported only for local logic tests under Node; unused in the browser. */
if (typeof module !== "undefined" && module.exports) {
  module.exports = { generateSequence, validateStrokes, TOTAL_SAMPLES };
}

/* ---------- browser UI ---------- */

if (typeof document !== "undefined") {
  const els = {
    screenConsent: document.getElementById("screen-consent"),
    screenDraw: document.getElementById("screen-draw"),
    screenFinish: document.getElementById("screen-finish"),
    writerIdInput: document.getElementById("writer-id-input"),
    consentCheckbox: document.getElementById("consent-checkbox"),
    startBtn: document.getElementById("start-btn"),
    consentStatus: document.getElementById("consent-status"),
    writerTagId: document.getElementById("writer-tag-id"),
    progressBar: document.getElementById("progress-bar"),
    progressFill: document.getElementById("progress-fill"),
    progressText: document.getElementById("progress-text"),
    referencePair: document.getElementById("reference-pair"),
    referenceImg: document.getElementById("reference-img"),
    referenceFallback: document.getElementById("reference-fallback"),
    referenceDigits: document.getElementById("reference-digits"),
    fallbackMain: document.getElementById("fallback-main"),
    fallbackModifier: document.getElementById("fallback-modifier"),
    canvas: document.getElementById("draw-canvas"),
    drawStatus: document.getElementById("draw-status"),
    undoBtn: document.getElementById("undo-btn"),
    clearBtn: document.getElementById("clear-btn"),
    nextBtn: document.getElementById("next-btn"),
    finishEarlyBtn: document.getElementById("finish-early-btn"),
    finishSummary: document.getElementById("finish-summary"),
    finishWriterId: document.getElementById("finish-writer-id"),
    exportBtn: document.getElementById("export-btn"),
    restartBtn: document.getElementById("restart-btn"),
    finishStatus: document.getElementById("finish-status"),
    exportPreview: document.getElementById("export-preview"),
  };

  const state = {
    writerId: null,
    consentTimestamp: null,
    sequence: [],
    index: 0,
    samples: [],
    strokes: [],       // current glyph: array of strokes of [x, y] 0..1
    activeStroke: null,
  };

  function setStatus(el, message, isError) {
    el.textContent = message || "";
    el.classList.toggle("error", Boolean(isError));
  }

  function generateWriterId() {
    const alphabet = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"; // no 0/O/1/I/L
    let id = "W-";
    if (window.crypto && window.crypto.getRandomValues) {
      const buf = new Uint8Array(6);
      window.crypto.getRandomValues(buf);
      buf.forEach((b) => { id += alphabet[b % alphabet.length]; });
    } else {
      for (let i = 0; i < 6; i++) {
        id += alphabet[Math.floor(Math.random() * alphabet.length)];
      }
    }
    return id;
  }

  /* ----- screen 1: consent ----- */

  els.consentCheckbox.addEventListener("change", () => {
    els.startBtn.disabled = !els.consentCheckbox.checked;
  });

  els.startBtn.addEventListener("click", () => {
    if (!els.consentCheckbox.checked) {
      setStatus(els.consentStatus,
                "Please tick the consent box to continue.", true);
      return;
    }
    const entered = els.writerIdInput.value.trim();
    if (entered && !/^[A-Za-z0-9_-]{3,32}$/.test(entered)) {
      setStatus(els.consentStatus,
                "Writer ID may contain only letters, digits, '-' and '_' " +
                "(3-32 characters), or leave it blank to generate one.",
                true);
      return;
    }
    state.writerId = entered || generateWriterId();
    state.consentTimestamp = new Date().toISOString();
    state.sequence = generateSequence(state.writerId, TOTAL_SAMPLES);
    state.index = 0;
    state.samples = [];
    state.strokes = [];
    els.writerTagId.textContent = state.writerId;
    els.screenConsent.hidden = true;
    els.screenFinish.hidden = true;
    els.screenDraw.hidden = false;
    showCurrentPair();
    els.screenDraw.scrollIntoView({ block: "start" });
  });

  /* ----- screen 2: drawing ----- */

  const ctx = els.canvas.getContext("2d");

  function redraw() {
    const w = els.canvas.width;
    const h = els.canvas.height;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#17202a";
    ctx.lineWidth = Math.max(6, w * 0.022);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    state.strokes.forEach((stroke) => {
      if (stroke.length === 1) {
        ctx.beginPath();
        ctx.arc(stroke[0][0] * w, stroke[0][1] * h,
                ctx.lineWidth / 2, 0, Math.PI * 2);
        ctx.fillStyle = "#17202a";
        ctx.fill();
        return;
      }
      ctx.beginPath();
      stroke.forEach((p, i) => {
        if (i === 0) ctx.moveTo(p[0] * w, p[1] * h);
        else ctx.lineTo(p[0] * w, p[1] * h);
      });
      ctx.stroke();
    });
  }

  function canvasPoint(event) {
    const rect = els.canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width;
    const y = (event.clientY - rect.top) / rect.height;
    return [
      Math.round(Math.max(0, Math.min(1, x)) * 10000) / 10000,
      Math.round(Math.max(0, Math.min(1, y)) * 10000) / 10000,
    ];
  }

  els.canvas.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    els.canvas.setPointerCapture(event.pointerId);
    state.activeStroke = [canvasPoint(event)];
    state.strokes.push(state.activeStroke);
    redraw();
  });
  els.canvas.addEventListener("pointermove", (event) => {
    if (!state.activeStroke) return;
    event.preventDefault();
    const point = canvasPoint(event);
    const last = state.activeStroke[state.activeStroke.length - 1];
    // Skip near-duplicate points to keep stroke data compact.
    if (Math.abs(point[0] - last[0]) + Math.abs(point[1] - last[1]) > 0.002) {
      state.activeStroke.push(point);
      redraw();
    }
  });
  function endStroke(event) {
    if (state.activeStroke) {
      state.activeStroke = null;
      redraw();
    }
  }
  els.canvas.addEventListener("pointerup", endStroke);
  els.canvas.addEventListener("pointercancel", endStroke);

  els.undoBtn.addEventListener("click", () => {
    state.strokes.pop();
    redraw();
    setStatus(els.drawStatus, state.strokes.length
      ? "Last stroke removed." : "Canvas is empty.", false);
  });
  els.clearBtn.addEventListener("click", () => {
    state.strokes = [];
    redraw();
    setStatus(els.drawStatus, "Canvas cleared. Draw the glyph again.", false);
  });

  function showCurrentPair() {
    const item = state.sequence[state.index];
    state.strokes = [];
    state.activeStroke = null;
    redraw();
    setStatus(els.drawStatus, "", false);

    els.progressText.textContent =
      (state.index + 1) + " / " + TOTAL_SAMPLES;
    els.progressFill.style.width =
      (state.index / TOTAL_SAMPLES * 100) + "%";
    els.progressBar.setAttribute("aria-valuenow", String(state.index));

    els.referencePair.textContent = item.pair;
    els.referenceDigits.textContent =
      "Main digit " + item.main + " · modifier digit " + item.modifier;
    els.fallbackMain.textContent = item.main;
    els.fallbackModifier.textContent = item.modifier;

    // Reference glyph image, added by the coordinator as
    // reference/<pair>.png (e.g. reference/42.png). Missing image ->
    // honest fallback text; the shape is never guessed by this page.
    els.referenceImg.hidden = true;
    els.referenceFallback.hidden = true;
    els.referenceImg.onload = () => {
      els.referenceImg.hidden = false;
      els.referenceFallback.hidden = true;
    };
    els.referenceImg.onerror = () => {
      els.referenceImg.hidden = true;
      els.referenceFallback.hidden = false;
    };
    els.referenceImg.alt =
      "Reference Gole glyph for decimal pair " + item.pair;
    els.referenceImg.src = "reference/" + item.pair + ".png";

    els.nextBtn.textContent =
      state.index === TOTAL_SAMPLES - 1 ? "Save & finish" : "Save & next";
  }

  els.nextBtn.addEventListener("click", () => {
    const problem = validateStrokes(state.strokes);
    if (problem) {
      setStatus(els.drawStatus, problem, true);
      return;
    }
    const item = state.sequence[state.index];
    redraw(); // ensure the PNG matches the final strokes exactly
    const dataUrl = els.canvas.toDataURL("image/png");
    state.samples.push({
      pair: item.pair,
      main: item.main,
      modifier: item.modifier,
      png_base64: dataUrl.split(",")[1],
      strokes: state.strokes.map((stroke) =>
        stroke.map((p) => [p[0], p[1]])),
    });

    state.index += 1;
    if (state.index >= TOTAL_SAMPLES) {
      showFinish();
    } else {
      showCurrentPair();
      setStatus(els.drawStatus,
                "Saved. " + state.samples.length + " of " +
                TOTAL_SAMPLES + " done.", false);
    }
  });

  els.finishEarlyBtn.addEventListener("click", () => {
    if (state.strokes.length > 0) {
      setStatus(els.drawStatus,
                "You have an unsaved drawing. Press “Save & next” to " +
                "keep it, or “Clear” to discard it, then finish early.",
                true);
      return;
    }
    if (state.samples.length === 0) {
      setStatus(els.drawStatus,
                "Nothing to export yet — draw at least one glyph, or " +
                "close this page to withdraw (nothing is saved).", true);
      return;
    }
    showFinish();
  });

  /* ----- screen 3: finish / export ----- */

  function buildExport() {
    return {
      schema_version: 1,
      writer_id: state.writerId,
      consent_timestamp: state.consentTimestamp,
      consent_version: CONSENT_VERSION,
      planned_samples: TOTAL_SAMPLES,
      completed_samples: state.samples.length,
      samples: state.samples,
    };
  }

  function showFinish() {
    els.screenDraw.hidden = true;
    els.screenFinish.hidden = false;
    els.finishWriterId.textContent = state.writerId;
    els.finishSummary.textContent =
      state.samples.length >= TOTAL_SAMPLES
        ? "You completed all " + TOTAL_SAMPLES + " glyphs. Thank you!"
        : "You completed " + state.samples.length + " of " +
          TOTAL_SAMPLES + " glyphs. Partial sets are still useful — " +
          "thank you!";
    const preview = buildExport();
    preview.samples = preview.samples.map((s) => ({
      pair: s.pair,
      main: s.main,
      modifier: s.modifier,
      png_base64: "<base64 PNG, " + s.png_base64.length + " chars>",
      strokes: "<" + s.strokes.length + " stroke(s), " +
        s.strokes.reduce((n, st) => n + st.length, 0) + " points>",
    }));
    els.exportPreview.textContent = JSON.stringify(preview, null, 2);
    setStatus(els.finishStatus, "", false);
    els.screenFinish.scrollIntoView({ block: "start" });
  }

  els.exportBtn.addEventListener("click", () => {
    const payload = JSON.stringify(buildExport(), null, 2);
    const blob = new Blob([payload], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "gole-handwriting-" + state.writerId + ".json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setStatus(els.finishStatus,
              "Downloaded gole-handwriting-" + state.writerId +
              ".json — please hand this file to the coordinator.", false);
  });

  els.restartBtn.addEventListener("click", () => {
    state.writerId = null;
    state.consentTimestamp = null;
    state.sequence = [];
    state.index = 0;
    state.samples = [];
    state.strokes = [];
    els.writerIdInput.value = "";
    els.consentCheckbox.checked = false;
    els.startBtn.disabled = true;
    setStatus(els.consentStatus, "", false);
    els.screenFinish.hidden = true;
    els.screenDraw.hidden = true;
    els.screenConsent.hidden = false;
    els.screenConsent.scrollIntoView({ block: "start" });
  });

  redraw();
}
