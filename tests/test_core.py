"""Core tests (no TensorFlow, no model file, no network required).

Run from the repository root:

    python tests/test_core.py
    pytest tests/test_core.py        # optional, if pytest is installed

Covers the mod-97 check pair, tracking-number validation, glyph
normalisation, and a subset of the official gole-core adapter vectors
(tests/test_vectors.json, generated from @gole-number-system/gole-core).

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import json
import math
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))

import gole_adapter as g  # noqa: E402
from common import check_pair, normalise_glyph, validate_tracking  # noqa: E402

VECTORS_PATH = os.path.join(_HERE, "test_vectors.json")
SKIPPED = []


def test_check_pair_satisfies_mod97():
    for payload in ("1", "42", "00123", "948758", "12345678901234567890"):
        cc = check_pair(payload)
        assert len(cc) == 2 and cc.isdigit(), (payload, cc)
        assert int(payload + cc) % 97 == 1, (payload, cc)


def test_check_pair_rejects_bad_payload():
    for bad in ("", "12a3", " 12", "-5"):
        try:
            check_pair(bad)
        except ValueError:
            continue
        raise AssertionError(f"check_pair({bad!r}) should raise ValueError")


def test_validate_tracking_accepts_valid():
    payload = "948758"
    digits = payload + check_pair(payload)
    out = validate_tracking(digits)
    assert out == {"digits": digits, "length_ok": True,
                   "check_ok": True, "accepted": True}, out


def test_validate_tracking_rejects_tampered_check():
    payload = "948758"
    good = payload + check_pair(payload)
    bad = payload + ("00" if good[-2:] != "00" else "11")
    out = validate_tracking(bad)
    assert out["check_ok"] is False and out["accepted"] is False, out


def test_validate_tracking_rejects_bad_shapes():
    assert validate_tracking("")["accepted"] is False
    assert validate_tracking("123")["accepted"] is False        # odd length
    assert validate_tracking("12")["accepted"] is False         # too short
    assert validate_tracking("12ab")["accepted"] is False       # non-digit
    long_payload = "1" * 22
    too_long = long_payload + check_pair(long_payload)          # 24 digits
    out = validate_tracking(too_long)
    assert out["length_ok"] is False and out["accepted"] is False, out


def test_normalise_glyph_shape_and_range():
    import numpy as np
    gray = np.full((40, 30), 255, np.uint8)
    gray[10:30, 12:18] = 0  # dark stroke on light background
    out = normalise_glyph(gray)
    assert out.shape == (32, 32), out.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert float(out.max()) > 0.9  # ink maps near 1
    blank = normalise_glyph(np.full((20, 20), 255, np.uint8))
    assert blank.shape == (32, 32) and float(blank.max()) < 0.1


def _materialise(inp):
    kind = inp["kind"]
    if kind == "number":
        return inp["value"]
    if kind == "string":
        return inp["value"]
    if kind == "bigint":
        return int(inp["value"])
    if kind == "pua_text":
        return "".join(
            "".join(chr(g.GOLE_PUA_BASE + int(p)) for p in part)
            if isinstance(part, list) else part
            for part in inp["parts"])
    raise AssertionError(f"unknown input kind {kind!r}")


def test_adapter_official_vectors_subset():
    """First 3 vectors per function from the official gole-core set."""
    with open(VECTORS_PATH, encoding="utf-8") as fh:
        cases = json.load(fh)["cases"]
    per_fn = {}
    subset = []
    for case in cases:
        if per_fn.get(case["fn"], 0) < 3:
            subset.append(case)
            per_fn[case["fn"]] = per_fn.get(case["fn"], 0) + 1
    assert len(subset) >= 15, per_fn  # every adapter function represented
    for case in subset:
        fn = getattr(g, case["fn"])
        value = _materialise(case["input"])
        options = case["options"] or {}
        result = fn(value, **options) if options else fn(value)
        if case["expected_is_nan"]:
            assert isinstance(result, float) and math.isnan(result), case["id"]
            continue
        expected = case["expected"]
        if isinstance(expected, str):
            assert result == expected, (case["id"], result, expected)
            assert [ord(c) for c in result] == case["expected_codepoints"]
        elif isinstance(expected, list):
            assert result == expected, (case["id"], result, expected)
        else:
            assert float(result) == float(expected), (case["id"], result)


def test_adapter_string_preserving_round_trip():
    parcel_id = "123456789012345678901"  # 21 digits: float would lose digits
    assert g.fromGoleString(g.toGole(parcel_id)) == "0" + parcel_id
    assert g.fromGoleString(g.toGolePUA(parcel_id)) == "0" + parcel_id
    assert g.fromGoleString(g.toGolePUA("00123")) == "000123"
    assert g.GOLE_PUA_BASE == 0xE441
    assert g.toGolePUA(99) == chr(0xE441 + 99)
    assert g.fromGolePUA(chr(0xE441 + 99)) == "99"

def test_reference_glyphs_present():
    """The collection app needs one reference image per pair (00-99)."""
    ref_dir = os.path.normpath(os.path.join(_HERE, "..", "app", "reference"))
    if not os.path.isdir(ref_dir):
        SKIPPED.append("app/reference/ not present")
        return
    missing = [f"{p:02d}.png" for p in range(100)
               if not os.path.isfile(os.path.join(ref_dir, f"{p:02d}.png"))]
    assert not missing, f"missing reference glyphs: {missing[:5]}"


def _load_result(name):
    path = os.path.normpath(os.path.join(_HERE, "..", "results", name))
    if not os.path.isfile(path):
        SKIPPED.append(f"results/{name} not present")
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def test_q3_v2_confusion_consistency():
    """V2 per-model errors must sum and match reported accuracy."""
    d = _load_result("q3_v2_confusion_analysis.json")
    if d is None:
        return
    assert d["genuine_writers"] == 0
    for mk, v in d["models"].items():
        e = v["error_split"]
        assert e["main_only_wrong"] + e["modifier_only_wrong"] \
            + e["both_wrong"] == v["errors"], mk
        assert abs(v["pair_acc"] - (1 - v["errors"] / v["n"])) < 1e-9, mk
    # A2 confusions are A2's, not A1's (V2 attribution correction)
    a1 = {(t["true"], t["pred"]) for t in
          d["v1_record_q3_metrics_json"]["model_A1_kaggle_printed_only"]
          ["top_confused"]}
    a2 = {(t["true"], t["pred"]) for t in
          d["v1_record_q3_metrics_json"]["model_A2_font_printed"]
          ["top_confused"]}
    assert ("91", "01") in a2 and ("91", "01") not in a1
    assert ("26", "29") in a1


def test_q3_virtual_writers_and_leakage():
    vw = _load_result("q3_virtual_writers.json")
    leak = _load_result("q3_v2_leakage_checks.json")
    if vw is None or leak is None:
        return
    assert vw["genuine_writers"] == 0
    assert len(vw["profiles_SYN001_030"]) == 30
    assert len(vw["unseen_profiles_SYN031_035"]) == 5
    for mk, v in vw["unseen_evaluation"].items():
        assert v["n"] == 2500 and 0 <= v["pair_acc"] <= 1, mk
    assert leak["exact_duplicate_samples_sha256"][
        "duplicate_hash_groups"] == 0
    assert all(not v for v in
               leak["profile_overlap_across_splits"].values())


def test_q3_penstyles_consistency():
    """Pen-styles virtual-writer metrics: splits, duplicates, accuracy."""
    d = _load_result("q3_penstyles_metrics.json")
    if d is None:
        return
    assert d["genuine_writers"] == 0
    v = d["verification"]
    assert v["manifest_rows"] == 15000 and v["missing_files"] == 0
    assert v["splits"]["train"]["n"] == 10500
    assert v["splits"]["validation"]["n"] == 2000
    assert v["splits"]["test"]["n"] == 2500
    assert all(not x for x in v["profile_overlap_across_splits"].values())
    assert v["exact_duplicates_pixel_arrays_sha256"]["duplicate_hash_groups"] == 0
    ev = d["pen_styles_test_evaluation_n2500_SIM26_30_unseen_by_A1_A2_B"]
    for mk, m in ev.items():
        e = m["error_split"]
        assert e["main_only_wrong"] + e["modifier_only_wrong"] \
            + e["both_wrong"] == m["errors"], mk
        assert abs(m["pair_acc"] - (1 - m["errors"] / m["n"])) < 1e-9, mk
        assert set(m["profile_wise_pair_acc"]) == {
            "SIM26", "SIM27", "SIM28", "SIM29", "SIM30"}, mk
    assert ev["B2_penstyles_trained"]["pair_acc"] > \
        ev["B_synth_trained"]["pair_acc"] > ev["A2_font_printed"]["pair_acc"]


def _all_tests():
    return [(name, obj) for name, obj in sorted(globals().items())
            if name.startswith("test_") and callable(obj)]


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in _all_tests():
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")
        except Exception as exc:  # unexpected error is also a failure
            failed += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"PASS {name}")
    for item in SKIPPED:
        print(f"SKIP {item}")
    print(f"RESULT: {passed} passed, {failed} failed, "
          f"{len(SKIPPED)} skipped")
    sys.exit(1 if failed else 0)
