#!/usr/bin/env bash
# E027 — does the physics channel contribute anything? (Issue #4, user request
# 2026-11-25)
#
# The claim under test is narrow and it is the innovation's: "fusing a
# Wiener-initialised prior into a dual-branch network improves reconstruction".
# The only comparison that can support it trains TWO arms that differ in exactly
# one thing -- whether the physics branch receives prior content -- under the
# SAME prior:
#
#   treatment  P3_DualAdaptive          phys_control=none
#   control    P3_DualAdaptive          phys_control=interp_only
#
# Both see the same Y, the same mask, the same kernel, the same operator, the
# same budget. Evaluating an identity-prior-trained network with the paper kernel
# would be an out-of-distribution comparison (Issue #4 forbids it), which is why
# this script trains rather than re-uses.
#
# PRIOR_MODE selects the operator that produces the candidate:
#   wiener          fill the holes, then one global 3-D FFT Wiener (historical)
#   iterdc:L:S      mask-aware iterative inverse, never forms the fill
#
# Usage:
#   DRY=1 PRIOR_MODE=wiener bash spur_mpm/experiments/run_e027_psf_arms.sh
#   PRIOR_MODE=wiener        GPU=0 bash spur_mpm/experiments/run_e027_psf_arms.sh
#   PRIOR_MODE=iterdc:0.01:8 GPU=0 bash spur_mpm/experiments/run_e027_psf_arms.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${FOLD:=0}" "${SEED:=0}" "${STEPS:=3000}" "${BATCH:=8}" "${ACCUM:=1}"
: "${PRIOR_MODE:=wiener}" "${LAM:=}" "${GPU:=}" "${DRY:=1}"
# Measured on 2026-12-01: this arm reserves 19.3 GB at batch 8 and
# about 10 GB at batch 4, so the queue asks for the smaller footprint
# and halves the activation by splitting the batch (same effective 8).
: "${NEED_MB:=11500}"
: "${OUT:=runs/E027_literature_psf}"
: "${CFG:=spur_mpm/configs/experiments/E027_literature_psf_figures.yaml}"
: "${INDEX:=data_local/dryad_cache/index_cohort.json}"
: "${SPLIT:=spur_mpm/experiments/E020_cohort/split.json}"

# lambda: 0.005 was frozen for the fill-then-Wiener operator (E027 config); the
# mask-aware inverse needs its own value, and M1b measured 0.01 to be the point
# where the literature kernel stops costing anything. Each mode's value is
# recorded in the run config, so the two modes are never compared as if they
# shared a regularisation.
if [[ -z "$LAM" ]]; then
  if [[ "$PRIOR_MODE" == wiener ]]; then LAM=0.005; else LAM=0.01; fi
fi

mkdir -p "$OUT/logs"
MODE_TAG="${PRIOR_MODE//[:.]/_}"
TAG="E027_psras_yz_k2_kz2_fold${FOLD}_s${SEED}_${MODE_TAG}"
if [[ "$DRY" != 1 && -z "$GPU" ]]; then
  echo "Set GPU=<owned GPU index> for training and evaluation" >&2; exit 2
fi
if [[ "$DRY" != 1 ]]; then
  source spur_mpm/experiments/_gpu_gate.sh
  gpu_guard "$GPU" "$NEED_MB" || exit 2
fi
JOB_TIMEOUT="${JOB_TIMEOUT:-9000}"

common=(--config "$CFG" --fold "$FOLD" --seed "$SEED"
        --set "data.index=$INDEX" --set "data.split=$SPLIT"
        --set "physics.prior_mode=$PRIOR_MODE"
        --set "physics.lam=$LAM"
        --set "train.steps=$STEPS" --set "train.batch=$BATCH"
        --set "train.accum=$ACCUM")

run_train () {   # run_train <name> <phys_control>
  local name="$1" ctrl="$2"
  local dir="$OUT/$name"
  local args=(--arm P3_DualAdaptive --name "$name" --out-root "$OUT"
              "${common[@]}" --set "model.phys_control=$ctrl")
  if [[ "$DRY" == 1 ]]; then
    printf 'DRY train:'; printf ' %q' python -m spur_mpm.train "${args[@]}"; echo
    return 0
  fi
  if [[ -s "$dir/final_val.json" && -s "$dir/best.pt" ]]; then
    echo "skip train $name: $dir is complete"; return 0
  fi
  [[ ! -e "$dir" ]] || { echo "Refuse overwrite: $dir" >&2; exit 3; }
  CUDA_VISIBLE_DEVICES="$GPU" timeout "$JOB_TIMEOUT" \
    python -m spur_mpm.train "${args[@]}"
  [[ -s "$dir/final_val.json" && -s "$dir/best.pt" ]] || {
    echo "Training incomplete for $dir" >&2; exit 4; }
}

run_eval () {   # run_eval <name> <phys_control>
  local name="$1" ctrl="$2"
  local dir="$OUT/${name}_test"
  local args=(--arm P3_DualAdaptive --split test --out "$dir"
              "${common[@]}" --set "model.phys_control=$ctrl"
              --ckpt "$OUT/$name/best.pt")
  if [[ "$DRY" == 1 ]]; then
    printf 'DRY eval:'; printf ' %q' python -m spur_mpm.evaluate "${args[@]}"; echo
    return 0
  fi
  if [[ -s "$dir/summary.json" ]]; then
    echo "skip eval $name: $dir already has summary.json"; return 0
  fi
  [[ ! -e "$dir" ]] || { echo "Refuse overwrite: $dir" >&2; exit 3; }
  CUDA_VISIBLE_DEVICES="$GPU" timeout "$JOB_TIMEOUT" \
    python -m spur_mpm.evaluate "${args[@]}"
}

echo "E027 arms: prior_mode=$PRIOR_MODE lam=$LAM tag=$TAG"
run_train "${TAG}_phys" none
run_eval  "${TAG}_phys" none
run_train "${TAG}_ctrl" interp_only
run_eval  "${TAG}_ctrl" interp_only

echo "E027 $TAG finished. Both arms kept whatever the sign."
