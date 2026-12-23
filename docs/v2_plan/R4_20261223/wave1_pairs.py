"""Read-only paired audit of the historical Wave 1 CSV. Python 3.10+, standard library.
Run from the repository root. Pass a CSV path or - for stdin as the first argument.
This is descriptive. Factors reuse movies. Positive near_abs deltas mean harm.
"""
import csv
import math
from pathlib import Path
from statistics import mean, median
import sys

DEFAULT = "reports/v2/phase2_wave1_analysis_20261217/charts_and_tables/per_movie_metrics.csv"
path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
with (sys.stdin if path == "-" else Path(path).open(encoding="utf-8-sig", newline="")) as f:
    rows = list(csv.DictReader(f))
data = {(r["sample_id"], r["arm"], float(r["photon_reduction"])): r for r in rows}
movies = sorted({k[0] for k in data})
assert len(data) == len(rows) == 245 and len(movies) == 5
ad = "ad_recon_func_psis_ky4"
pg = "lp6x_ad_recon_pg_dc"
hard = "lp6x_ad_recon_hard_dc"
st = "I0_psis_st"
gauss = "I0_gauss_psis"
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["A","B","photon_reduction","metric","mean_A_minus_B","median","wins",
                 "external_mean","loo_mean_min","loo_mean_max", *movies])
def compare(a, b, factor, metric="event_f1"):
    ds = []
    ext = []
    for movie in movies:
        x, y = (data[movie, arm, factor] for arm in (a,b))
        assert all(x[k] == y[k] for k in ("tier","frames","n_rois"))
        delta = float(x[metric]) - float(y[metric])
        assert math.isfinite(delta)
        ds.append(delta)
        if x["tier"] == "external_lab":
            ext.append(delta)
    assert len(ext) == 4
    loo = [mean(ds[:i] + ds[i+1:]) for i in range(len(ds))]
    wins = sum((d < 0 if metric == "near_abs" else d > 0) for d in ds)
    fmt = lambda x: f"{x:.6f}"
    writer.writerow([a, b, factor, metric, fmt(mean(ds)), fmt(median(ds)), wins,
                     *map(fmt, [mean(ext), min(loo), max(loo), *ds])])

for factor in (1,4,6,10):
    for a,b in [(ad,st),(pg,st),(pg,gauss),(pg,hard),(pg,ad)]:
        compare(a,b,factor)
for a,b,factor in [(ad,st,1),(pg,st,6),(pg,gauss,6),(pg,hard,6)]:
    for metric in ("r","near_abs"):
        compare(a,b,factor,metric)
