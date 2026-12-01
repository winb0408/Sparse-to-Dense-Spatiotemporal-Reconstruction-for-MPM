#!/usr/bin/env bash
# Queue for E027's physics-channel test: the direct comparison first, then the
# mask-aware operator. Each step waits for a card under the occupancy ceiling;
# the experiment script re-checks the gate itself, so a card that fills between
# the poll and the launch is refused rather than pushed.
#
# In the repository (not /tmp) because the last /tmp queue did not survive the
# session that wrote it -- see docs/BRANCHES.md and the E026 log entry.
set -uo pipefail
cd "$(dirname "$0")/../.."
source spur_mpm/experiments/_gpu_gate.sh

DRY="${DRY:-0}"
# Owner, 2026-12-01: do not wait for a percentage; wait for room for THIS job.
NEED="${GPU_NEED_MB:-11500}"
TS=$(date +%Y%m%d_%H%M)
LOG="runs/E027_QUEUE_${TS}.log"
mkdir -p runs
# The step logs live under $OUT/logs; without this the redirect below fails
# before the experiment runs and every attempt "fails" in the same second --
# which is exactly what happened on the first run of this queue (6 attempts).
mkdir -p runs/E027_literature_psf/logs
say () { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG"; }

wait_gpu () {
  local idx
  while true; do
    if idx=$(gpu_free_index "$NEED" 0 1 3); then printf '%s\n' "$idx"; return 0; fi
    sleep 600
  done
}

run_step () {   # run_step <label> <log> <env...> -- <cmd...>
  local label="$1" log="$2"; shift 2
  local envs=() attempt rc=0
  while [[ "$1" != "--" ]]; do envs+=("$1"); shift; done
  shift
  if [[ "$DRY" == "1" ]]; then
    printf 'DRY %s:' "$label"; printf ' %q' env "${envs[@]}" GPU='<idx>' "$@"; echo
    return 0
  fi
  for attempt in 1 2 3; do
    G=$(wait_gpu); say "$label -> GPU $G (attempt $attempt)"
    env "${envs[@]}" GPU="$G" "$@" >> "$log" 2>&1
    rc=$?
    say "$label exited rc=$rc"
    [[ $rc -eq 0 ]] && return 0
    say "$label failed; retrying in 10 min"; sleep 600
  done
  return $rc
}

say "E027 queue start: direct comparison (wiener), then mask-aware (iterdc)"

run_step "E027 wiener arms" "runs/E027_literature_psf/logs/arms_wiener_${TS}.log" \
  DRY=0 PRIOR_MODE=wiener BATCH=4 ACCUM=2 GPU_NEED_MB="$NEED" -- bash spur_mpm/experiments/run_e027_psf_arms.sh

run_step "E027 iterdc arms" "runs/E027_literature_psf/logs/arms_iterdc_${TS}.log" \
  DRY=0 PRIOR_MODE=iterdc:0.01:8 BATCH=4 ACCUM=2 GPU_NEED_MB="$NEED" -- bash spur_mpm/experiments/run_e027_psf_arms.sh

say "E027 queue done"
