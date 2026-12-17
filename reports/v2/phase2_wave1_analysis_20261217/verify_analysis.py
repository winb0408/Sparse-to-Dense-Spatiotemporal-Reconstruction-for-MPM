#!/usr/bin/env python3
"""Independently compare the static CSVs to source JSON; no inference or GPU."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

from PIL import Image

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "phase2_neurofinder_results.json"
EXPECTED_SOURCE = "f69efa5cbac5c51f3fbbce45fb89cf145b2c6c2cfb1fc65d40037fb52ef8e418"
PATHS = {
    "r": ("metrics", "dff_pearson_median"),
    "event_f1": ("metrics", "event_f1"),
    "nrmse": ("metrics", "dff_nrmse_median"),
    "near_abs": ("metrics", "delta_r_near_abs"),
    "peak_rel_error": ("metrics", "peak_rel_error_mean"),
    "peak_attenuation": ("metrics", "peak_attenuation_mean"),
    "onset_abs_ms": ("metrics", "onset_lag_abs_ms"),
    "picp90": ("roi_picp90",),
    "aurc": ("roi_risk_coverage", "aurc"),
    "cnr_error": ("cnr", "all", "cnr_gt_err", "median"),
    "cnr_spatial_pool": ("cnr", "all", "cnr_spat_pool", "median"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def value(row, path):
    for key in path:
        if row is None:
            return None
        row = row[key]
    return row


checks = 0


def eq(actual, expected):
    global checks
    checks += 1
    if expected is None:
        assert actual == "", (actual, expected)
    else:
        assert math.isclose(float(actual), float(expected), rel_tol=1e-13, abs_tol=1e-13), (actual, expected)


def main():
    global checks
    assert digest(SOURCE) == EXPECTED_SOURCE
    data = json.loads(SOURCE.read_text())
    raw = data["rows"]
    index = {(r["sample_id"], r["arm"], float(r["photon_reduction"])): r for r in raw}
    assert len(index) == len(raw) == 245
    flat = load_csv(ROOT / "charts_and_tables/per_movie_metrics.csv")
    assert len(flat) == 245
    assert {(r["sample_id"], r["arm"], float(r["photon_reduction"])) for r in flat} == set(index)
    for row in flat:
        original = index[(row["sample_id"], row["arm"], float(row["photon_reduction"]))]
        for key, path in PATHS.items():
            eq(row[key], value(original, path))
        eq(row["frames"], data["package_frames"][row["sample_id"]])
        eq(row["n_rois"], original["metrics"]["n_rois"])
    for name, count in [("summary_by_arm_factor.csv", 49), ("pressure_summary.csv", 24)]:
        rows = load_csv(ROOT / "charts_and_tables" / name)
        assert len(rows) == count
        for row in rows:
            selected = [r for r in raw if r["arm"] == row["arm"] and r["photon_reduction"] == float(row["photon_reduction"])]
            assert len(selected) == 5
            for key, path in PATHS.items():
                vals = [value(r, path) for r in selected]
                expected = None if all(v is None for v in vals) else math.fsum(vals) / len(vals)
                eq(row[key], expected)
    sensitivity = load_csv(ROOT / "aggregation_sensitivity/aggregation_sensitivity.csv")
    assert len(sensitivity) == 72
    for row in sensitivity:
        selected = [r for r in raw if r["arm"] == row["arm"] and r["photon_reduction"] == float(row["photon_reduction"])]
        if row["aggregation"] == "external4_mean":
            # Independent membership check, not just trusting the tier label.
            selected = [r for r in selected if r["sample_id"] != "neurofinder.02.01"]
            assert len(selected) == 4 and all(r["tier"] == "external_lab" for r in selected)
        else:
            assert len(selected) == 5
        for key, path in PATHS.items():
            vals = [value(r, path) for r in selected]
            expected = None if all(v is None for v in vals) else (
                statistics.median(vals) if row["aggregation"] == "all5_median" else math.fsum(vals) / len(vals))
            eq(row[key], expected)
    for script in (ROOT / "build_analysis.py", ROOT / "verify_analysis.py"):
        ast.parse(script.read_text())
    source_manifests = []
    for name in ["charts_and_tables", "aggregation_sensitivity"]:
        path = ROOT / name / "source_manifest.json"
        manifest = json.loads(path.read_text())
        assert manifest["source_sha256"] == EXPECTED_SOURCE
        for file_name, expected in manifest["outputs"].items():
            assert digest(path.parent / file_name) == expected
        source_manifests.append(str(path))
    pngs = sorted(ROOT.rglob("*.png"))
    assert len(pngs) == 8
    for path in pngs:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            assert image.width == 3240 and image.height in [1800, 1890]
            assert image.getextrema()[0][1] > image.getextrema()[0][0]
    pdf_pages = {}
    for path in sorted(ROOT.rglob("*.pdf")):
        info = subprocess.check_output(["pdfinfo", str(path)], text=True)
        pages = int(re.search(r"^Pages:\s*(\d+)", info, re.M).group(1))
        assert pages == (3 if path.name.startswith("pressure_comparison") else 1)
        pdf_pages[str(path.relative_to(ROOT))] = pages
    broken = []
    local_links = 0
    for path in ROOT.rglob("*.md"):
        for target in re.findall(r"\]\((/[^)]+)\)", path.read_text()):
            local_links += 1
            if not Path(target.split("#", 1)[0]).exists():
                broken.append((str(path), target))
    assert not broken, broken
    assert digest(SOURCE) == EXPECTED_SOURCE
    result = {
        "status": "PASS", "scalar_comparisons": checks,
        "source_sha256_unchanged": EXPECTED_SOURCE,
        "csv_rows": {"per_movie": 245, "arm_factor": 49, "pressure": 24, "sensitivity": 72},
        "pngs_checked": len(pngs), "pdf_pages": pdf_pages,
        "local_links_checked": local_links, "broken_local_links": broken,
        "source_manifests_verified": source_manifests,
        "final_builder_sha256": digest(ROOT / "build_analysis.py"),
        "note": "Main figures were rendered before adding sensitivity-only mode; their manifest retains the original render-time script hash.",
        "no_inference_or_gpu": True,
    }
    target = ROOT / "verification.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
