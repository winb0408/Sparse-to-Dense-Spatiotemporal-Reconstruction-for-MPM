"""Run from the SPUR-MPM repository at bf19a7a, with Python 3.10+, NumPy and SciPy.
Usage: python SPUR_MPM_v2_R3_checks.py [repository_root]
This reads reports and loads selected Python functions. No GPU, training or writes.
The diagnostic examples use synthetic arrays, not unpublished imaging data.
"""
import ast
import csv
import hashlib
import json
import math
import runpy
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median
import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
rep = root / "reports/v2"
src = root / "spur_mpm/v2"
raw = (rep / "phase2_neurofinder_results.json").read_bytes()
digest = hashlib.sha256(raw).hexdigest()
assert digest == "f69efa5cbac5c51f3fbbce45fb89cf145b2c6c2cfb1fc65d40037fb52ef8e418", digest
data = json.loads(raw)
rows = data["rows"]
def key(x):
    return (x["sample_id"], x["arm"], float(x["photon_reduction"]))
def select(x, path):
    for part in path.split("."):
        if x is None:
            return None
        x = x[part]
    return x
columns = dict(r="metrics.dff_pearson_median", event_f1="metrics.event_f1",
               nrmse="metrics.dff_nrmse_median", near_abs="metrics.delta_r_near_abs",
               peak_rel_error="metrics.peak_rel_error_mean", peak_attenuation="metrics.peak_attenuation_mean",
               onset_abs_ms="metrics.onset_lag_abs_ms", picp90="roi_picp90", aurc="roi_risk_coverage.aurc",
               cnr_error="cnr.all.cnr_gt_err.median", cnr_spatial_pool="cnr.all.cnr_spat_pool.median")
with (rep / "phase2_wave1_analysis_20261217/charts_and_tables/per_movie_metrics.csv").open(encoding="utf-8-sig") as f:
    csv_rows = list(csv.DictReader(f))
by_key = {key(r):r for r in csv_rows}
assert len(rows) == len(csv_rows) == len(by_key) == len(set(map(key, rows))) == 245
assert not data["invalid_predictions"]
for r in rows:
    for col, p in columns.items():
        x = select(r,p)
        y = by_key[key(r)][col]
        assert (x is None and y == "") or math.isclose(x, float(y), rel_tol=1e-13, abs_tol=1e-13)
print("SHA-256 OK; checked",len(rows)*len(columns),"values including empty fields")
print("Factors",Counter(key(r)[2] for r in rows),"frames",sum(data["package_frames"].values()))
print("Each condition uses the same five movies. Differences below are descriptive.")
ids = sorted(data["package_frames"])
print("Order",ids)
ad = "ad_recon_func_psis_ky4"
pg = "lp6x_ad_recon_pg_dc"
for f in [1,4,6,10]:
    first = ad if f==1 else pg
    others = ["no_funcloss","unet3d_l1_psis_ky4","I0_psis_st","ad_recon_func_static_ky4"] if f==1 else ["lp6x_ad_recon_hard_dc","lp6x_unet3d_l1_psis","I0_gauss_psis"]
    for b in others:
        diffs = [float(by_key[i, first, f]["event_f1"])-float(by_key[i, b, f]["event_f1"]) for i in ids]
        print(f,first,"minus",b,"F1",np.round(diffs,4),"mean/median/wins",round(mean(diffs),4),round(median(diffs),4),sum(x>0 for x in diffs))
for f in [1,6]:
    for arm in ([ad,"unet3d_l1_psis_ky4","I0_psis_st","no_funcloss"] if f==1 else [pg,"lp6x_unet3d_l1_psis","lp6x_ad_recon_hard_dc"]):
        arm_rows = [r for r in rows if key(r)[1:]==(arm,f)]
        for ext in [False,True]:
            sub = [r for r in arm_rows if not ext or r["tier"]=="external_lab"]
            metrics = ["event_precision","event_recall","event_f1","dff_pearson_median","dff_nrmse_median","delta_r_near_abs","peak_rel_error_mean"]
            print(f,arm,"external" if ext else "all",{k:round(mean(r["metrics"][k] for r in sub),5) for k in metrics})
print("PICP within 0.86 to 0.94",sum(0.86<=float(by_key[i,ad,1]["picp90"])<=0.94 for i in ids))
print("Dense self-comparison peak errors",[round(float(by_key[i,"SPARC_oracle_anchor",1]["peak_rel_error"]),6) for i in ids])
print("LP6 PG chosen",data["best_checkpoints"][pg])
print("Native normalized read variance",[(key(r)[0],r["pg_read_var_override"]) for r in rows if key(r)[1:]==(ad,1)])
for dataset in ("minivess","dryad_3p"):
    arms = json.loads((rep / f"phase1_{dataset}_results.json").read_text())["arms"]
    for metric in ("psnr_missing","psnr_full","skel_recall","cldice","skel_f1"):
        def vals(arm):
            return np.array([r[metric] for r in sorted(arms[arm]["folds"],key=lambda r:r["fold"])])
        a = vals("unet3d_l1_staggered")
        b = vals("unet3d_l1_static")
        c = vals("ad_recon_staggered_notopo" if dataset=="minivess" else "ad_recon_staggered_pg")
        print(dataset,metric,"delta sampling by fold",np.round(a-b,5),"mean",round((a-b).mean(),5),"AD minus matched UNet",round((c-a).mean(),5))
for ds in json.loads((rep/"phase1_cnr_r2_closure.json").read_text())["datasets"]:
    bad = Counter()
    for r in ds["rows"]:
        a,b = sorted([r["fg_picp90"],r["bg_picp90"]])
        if not a-1e-9<=r["picp90"]<=b+1e-9:
            bad[r["arm"]]+=1
    print(ds["dataset"],"overall PICP outside subgroup range",sum(bad.values()),"/",len(ds["rows"]),bad)

# Exercise the actual metric and mask code on controlled inputs.
fn = runpy.run_path(str(src/"metrics/functional.py"))
x = np.zeros((1,40))
x[0,[12,14,15,16,17,18,19]] = [3,6,8,10,11,12,13]
print("Two rising peaks; identical input peak error",fn["evaluate_single_neuron_traces"](x,x)["peak_rel_error_mean"])
y = 20 + np.random.default_rng(21).normal(size=1000)
y[10::30] += 20
for pred in (y, y-18, y-19):
    p,g = [fn["compute_dff"](t)[0] for t in (pred,y)]
    d = fn["evaluate_single_neuron_traces"](p[None],g[None])
    print("Synthetic baseline",round(np.percentile(pred,20),4),{k:round(d[k],5) for k in ("dff_pearson_median","dff_nrmse_median","peak_rel_error_mean","event_f1")})
m = runpy.run_path(str(src/"sampling.py"))
for pattern,ky,kz in [("static",2,2),("static",4,1),("staggered_yz",2,2)]:
    spec = m["SamplingSpecV2"]("ZYX",pattern,ky,kz)
    mask = m["generate_mask"]((24,128,4),spec)
    print(pattern,ky,kz,"fraction, planes visited",mask.mean(),mask.any(axis=(1,2)).sum())
# Select NumPy-only functions to avoid importing the GPU training stack.
m["__name__"]="__main__"
for path,names in [("physics/pg_dc.py",["NoiseModelParams","estimate_poisson_gaussian_params"]),("data/func_dataset.py",["fit_movie_obs_norm"])]:
    tree=ast.parse((src/path).read_text(encoding="utf-8"))
    tree.body=[n for n in tree.body if getattr(n,"name","") in names]
    exec("from __future__ import annotations\nfrom dataclasses import dataclass\n"+ast.unparse(tree),m)
spec=m["SamplingSpecV2"]("TYX","psis",4,1)
mask=m["generate_mask"]((32,72,72),spec)
v=np.random.default_rng(20).poisson(np.broadcast_to(np.linspace(15,140,72),mask.shape)).astype(float)
v2=v.copy()
v2[~mask]*=2
assert np.array_equal(v[mask],v2[mask])
for x in (v,v2):
    print("Unmasked fit",m["estimate_poisson_gaussian_params"](x),"masked fit",m["estimate_poisson_gaussian_params"](x,mask=mask))
v2=v.copy()
v2[:,1::4,:]*=3
assert np.array_equal(v[:,::4],v2[:,::4])
for x in (v,v2):
    print("Same static rows, PSIS normalization",m["fit_movie_obs_norm"](x,spec))
