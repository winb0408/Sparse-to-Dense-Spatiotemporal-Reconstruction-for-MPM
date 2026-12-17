"""Queue the Issue #6 Wave 1 Neurofinder training matrix.

GPU indices are physical indices; GPU 2 is rejected before any child process
is created.  Use one worker per GPU and let each worker run jobs serially.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from spur_mpm.v2.isolation import FORBIDDEN_GPU_INDICES, assert_v2_writable_path, query_gpu_free_mb, v2_paths


@dataclass(frozen=True)
class NeuroJob:
    arm: str
    seed: int
    overrides: tuple[str, ...]

    @property
    def run_name(self) -> str:
        return f"{self.arm}__s{self.seed}"


def build_wave1_jobs(*, updates: int = 4000, batch_size: int = 1, grad_accum: int = 8) -> list[NeuroJob]:
    common = (f"train.optimizer_updates={updates}", f"train.warmup_updates={max(10, updates // 20)}", f"train.batch_size={batch_size}", f"train.grad_accum={grad_accum}", "train.val_every_updates=400", "train.ckpt_every_updates=1000", "data.balance_by_group=true", "data.black_border=16")
    pure_l1 = ("loss.use_nll=false", "loss.w_hp=0.0", "loss.w_dt=0.0", "loss.w_corr=0.0", "loss.w_anti_bleed=0.0")
    jobs: list[NeuroJob] = []
    specs: list[tuple[str, list[int], tuple[str, ...]]] = [
        ("iris_static_ky4", [0], ("sampling.pattern=static", "model.name=iris_static", "model.dc_mode=none", *pure_l1)),
        ("unet3d_l1_static_ky4", [0], ("sampling.pattern=static", "model.name=unet3d_l1", "model.base_channels=24", "model.dc_mode=none", *pure_l1)),
        ("unet3d_l1_psis_ky4", [0], ("sampling.pattern=psis", "model.name=unet3d_l1", "model.base_channels=24", "model.dc_mode=none", *pure_l1)),
        ("ad_recon_func_static_ky4", [0], ("sampling.pattern=static", "model.name=ad_recon_func", "model.dc_mode=pg_soft")),
        ("ad_recon_func_psis_ky4", [0, 1, 2], ("sampling.pattern=psis", "model.name=ad_recon_func", "model.dc_mode=pg_soft")),
        ("no_funcloss", [0], ("sampling.pattern=psis", "model.name=ad_recon_func", "model.dc_mode=pg_soft", "loss.w_hp=0.0", "loss.w_dt=0.0", "loss.w_corr=0.0", "loss.w_anti_bleed=0.0")),
        ("no_anat_gate", [0], ("sampling.pattern=psis", "model.name=ad_recon_func", "model.use_anatomy_gate=false", "model.dc_mode=pg_soft")),
        ("no_anchor", [0], ("sampling.pattern=psis", "model.name=ad_recon_func", "model.use_baseline_anchor=false", "model.dc_mode=pg_soft")),
        ("hard_dc", [0], ("sampling.pattern=psis", "model.name=ad_recon_func", "model.dc_mode=hard")),
        ("no_dc", [0], ("sampling.pattern=psis", "model.name=ad_recon_func", "model.dc_mode=none")),
        ("lp6x_unet3d_l1_psis", [0], ("sampling.pattern=psis", "model.name=unet3d_l1", "model.base_channels=24", "model.dc_mode=none", *pure_l1, "data.low_photon_reduction=6.0")),
        ("lp6x_ad_recon_pg_dc", [0], ("sampling.pattern=psis", "model.name=ad_recon_func", "model.dc_mode=pg_soft", "data.low_photon_reduction=6.0")),
        ("lp6x_ad_recon_hard_dc", [0], ("sampling.pattern=psis", "model.name=ad_recon_func", "model.dc_mode=hard", "data.low_photon_reduction=6.0")),
        ("lp6x_ad_recon_no_dc", [0], ("sampling.pattern=psis", "model.name=ad_recon_func", "model.dc_mode=none", "data.low_photon_reduction=6.0")),
    ]
    for arm, seeds, overrides in specs:
        for seed in seeds:
            jobs.append(NeuroJob(arm, seed, common + overrides))
    return jobs


def _job_min_free_mb(job: NeuroJob, requested_min_free_mb: int) -> int:
    """Return a safe VRAM floor (MiB) for ``job`` based on measured batch=1 peaks.

    When ``requested_min_free_mb <= 0``, uses model-specific measured peak
    reserved headroom (+~450 MiB safety buffer): unet3d_l1=3800, iris_static=4800,
    ad_recon_func=6800.  When positive, respects ``requested_min_free_mb`` while
    never dipping below the model's measured safety floor unless explicitly
    lowered below 3000 (for tests).
    """
    overrides = set(job.overrides)
    if "model.name=unet3d_l1" in overrides:
        floor = 3800
    elif "model.name=iris_static" in overrides:
        floor = 4800
    else:
        floor = 6800
    if int(requested_min_free_mb) <= 0:
        return floor
    return max(int(requested_min_free_mb), floor) if int(requested_min_free_mb) >= 3000 else int(requested_min_free_mb)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _resolve_safe_tmpdir(out_root: Path) -> Path:
    """Choose a spacious, short-path temporary directory off the root ``/tmp``.

    PyTorch ``DataLoader`` workers create Unix domain sockets under ``TMPDIR``
    (``pymp-*/listener-*``).  When ``/tmp`` is full, DataLoader workers raise
    ``ENOSPC`` and leave parent trainers deadlocked.  Prefer ``/dev/shm`` (short
    path <107B AF_UNIX limit, large tmpfs), falling back to ``out_root/_tmp``.
    """
    explicit = os.environ.get("SPUR_MPM_TMPDIR", "").strip()
    candidates = [Path(explicit)] if explicit else []
    candidates.extend([Path(f"/dev/shm/spur_mpm_tmp_{os.getuid()}"), out_root / "_tmp"])
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / f".probe_{os.getpid()}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue
    return out_root / "_tmp"


def _is_run_actively_executing(run_name: str) -> bool:
    """Inspect own-user ``/proc/*/cmdline`` safely without touching D-state PIDs."""
    proc_root = Path("/proc")
    if not proc_root.exists():
        return False
    my_pid = str(os.getpid())
    my_uid = os.getuid()
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or entry.name == my_pid:
            continue
        try:
            if entry.stat().st_uid != my_uid:
                continue
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen >= 0:
                state_fields = stat_text[rparen + 1 :].split()
                if state_fields and state_fields[0] == "D":
                    continue
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        parts = [p.decode("utf-8", errors="ignore") for p in raw.split(b"\x00") if p]
        if "spur_mpm.v2.train" in parts:
            for i, tok in enumerate(parts[:-1]):
                if tok == "--name" and parts[i + 1] == run_name:
                    return True
    return False


def _try_claim_job(lock_dir: Path, run_dir: Path, run_name: str, *, gpu: int) -> TextIO | None:
    """Atomically claim ``run_name`` with a non-blocking ``flock`` if unclaimed."""
    if (run_dir / "summary.json").exists() or _is_run_actively_executing(run_name):
        return None
    lock_path = lock_dir / f"{run_name}.lock"
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return None
    if (run_dir / "summary.json").exists() or _is_run_actively_executing(run_name):
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    fh.write(f"pid={os.getpid()} gpu={gpu} started={int(time.time())}\n")
    fh.flush()
    return fh


def _release_claim(fh: TextIO | None) -> None:
    if fh is None:
        return
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


def _select_fitting_dynamic_job(
    jobs: list[NeuroJob],
    *,
    out_root: Path,
    lock_dir: Path,
    gpu: int,
    free_mb: int,
    requested_min_free_mb: int,
    skip_names: set[str],
) -> tuple[NeuroJob | None, TextIO | None, int]:
    """Claim the first unclaimed incomplete job whose VRAM gate fits ``free_mb``.

    Returns ``(job, lock_fh, min_unclaimed_gate_mb)``.
    """
    min_gate = 0
    for job in jobs:
        if job.run_name in skip_names:
            continue
        run_dir = out_root / job.run_name
        if (run_dir / "summary.json").exists() or _is_run_actively_executing(job.run_name):
            continue
        req_mb = _job_min_free_mb(job, requested_min_free_mb)
        if free_mb < req_mb:
            min_gate = req_mb if min_gate == 0 else min(min_gate, req_mb)
            continue
        claim = _try_claim_job(lock_dir, run_dir, job.run_name, gpu=gpu)
        if claim is not None:
            return job, claim, req_mb
    return None, None, min_gate


def _execute_job(
    job: NeuroJob,
    *,
    gpu: int,
    out_root: Path,
    log_dir: Path,
    env: dict[str, str],
    requested_min_free_mb: int,
    poll_sec: int,
    max_attempts: int = 5,
) -> bool:
    run_dir = out_root / job.run_name
    req_mb = _job_min_free_mb(job, requested_min_free_mb)
    cmd = [
        sys.executable, "-m", "spur_mpm.v2.train",
        "--base", "spur_mpm/configs/v2/base_func.yaml",
        "--config", "spur_mpm/configs/v2/phase2_neurofinder.yaml",
        "--fold", "0", "--seed", str(job.seed),
        "--out-root", str(out_root), "--name", job.run_name, "--resume",
    ]
    for override in job.overrides:
        cmd.extend(["--set", override])
    log_path = log_dir / f"{job.run_name}.log"
    proc = None
    for attempt in range(max(1, int(max_attempts))):
        while (query_gpu_free_mb(gpu) or 0) < req_mb:
            free_mb = query_gpu_free_mb(gpu) or 0
            print(f"WAIT GPU{gpu} ({job.run_name}): free={free_mb} MiB < gate={req_mb} MiB", flush=True)
            time.sleep(max(5, int(poll_sec)))
        print(f"START GPU{gpu} {job.run_name} attempt={attempt + 1} gate={req_mb}MiB", flush=True)
        start_offset = log_path.stat().st_size if log_path.exists() else 0
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== attempt {attempt + 1} (gpu={gpu}) ===\n")
            log.flush()
            proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        if proc.returncode == 0 and (run_dir / "summary.json").exists():
            print(f"DONE {job.run_name}", flush=True)
            return True
        with log_path.open("rb") as f:
            f.seek(start_offset)
            attempt_text = f.read().decode("utf-8", errors="replace")[-16_384:]
        oom = "out of memory" in attempt_text.lower() or "cuda error: out of memory" in attempt_text.lower()
        if not oom or attempt == max(1, int(max_attempts)) - 1:
            break
        print(f"OOM {job.run_name}; waiting before retry", flush=True)
        time.sleep(max(30, int(poll_sec)))
    print(f"FAIL {job.run_name}; see {log_path}", flush=True)
    return False


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--worker-idx", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--dynamic-queue", action="store_true", help="Shared flock-coordinated queue with VRAM-fit job claiming across multi-GPU/multi-slot workers")
    p.add_argument("--wait-pid", type=int, default=0, help="Wait for an existing training PID on this GPU to finish before pulling jobs")
    p.add_argument("--runs", default="", help="Optional comma-separated subset of run_names to execute")
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--out-root", type=Path, default=paths["runs"] / "phase2_neurofinder")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--min-free-mb", type=int, default=0, help="Physical GPU headroom gate in MiB (<=0 uses model-aware measured floors)")
    p.add_argument("--poll-sec", type=int, default=60)
    args = p.parse_args(argv)
    if args.gpu in FORBIDDEN_GPU_INDICES:
        raise RuntimeError("GPU 2 is forbidden by SPUR-MPM v2 isolation policy")
    out_root = assert_v2_writable_path(args.out_root)
    log_dir = assert_v2_writable_path(out_root / "_logs")
    lock_dir = assert_v2_writable_path(out_root / "_locks")
    out_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)
    jobs = build_wave1_jobs(updates=args.updates, batch_size=args.batch_size, grad_accum=args.grad_accum)
    if args.runs.strip():
        wanted = {x.strip() for x in args.runs.split(",") if x.strip()}
        jobs = [j for j in jobs if j.run_name in wanted]
    if args.dynamic_queue:
        assigned = jobs
        print(f"GPU {args.gpu}: dynamic-queue pool={len(assigned)} Wave 1 jobs (wait_pid={args.wait_pid})", flush=True)
    else:
        assigned = [j for i, j in enumerate(jobs) if i % args.num_workers == args.worker_idx]
        print(f"GPU {args.gpu}: assigned {len(assigned)}/{len(jobs)} Wave 1 jobs", flush=True)
    if args.dry_run:
        for job in assigned:
            print(job.run_name)
        return 0
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    safe_tmp = _resolve_safe_tmpdir(out_root)
    env["TMPDIR"] = str(safe_tmp)
    env["TEMP"] = str(safe_tmp)
    env["TMP"] = str(safe_tmp)
    print(f"GPU {args.gpu}: TMPDIR={safe_tmp}", flush=True)
    if args.wait_pid > 0 and _is_pid_alive(args.wait_pid):
        print(f"WAIT_PID GPU{args.gpu}: waiting for active training PID {args.wait_pid} to finish", flush=True)
        while _is_pid_alive(args.wait_pid):
            time.sleep(15)
        print(f"WAIT_PID GPU{args.gpu}: PID {args.wait_pid} exited; entering queue", flush=True)
    failed = 0
    if args.dynamic_queue:
        skip_names: set[str] = set()
        while True:
            incomplete = [j for j in assigned if not (out_root / j.run_name / "summary.json").exists() and j.run_name not in skip_names]
            if not incomplete:
                print(f"GPU {args.gpu}: dynamic queue drained (failed={failed})", flush=True)
                break
            free_mb = query_gpu_free_mb(args.gpu) or 0
            job, claim, min_gate = _select_fitting_dynamic_job(
                assigned,
                out_root=out_root,
                lock_dir=lock_dir,
                gpu=args.gpu,
                free_mb=free_mb,
                requested_min_free_mb=int(args.min_free_mb),
                skip_names=skip_names,
            )
            if job is None:
                if min_gate > 0:
                    print(f"WAIT GPU{args.gpu}: free={free_mb} MiB < min_fitting_gate={min_gate} MiB (remaining={len(incomplete)})", flush=True)
                else:
                    print(f"WAIT GPU{args.gpu}: all {len(incomplete)} remaining jobs currently claimed by other workers", flush=True)
                time.sleep(max(10, int(args.poll_sec)))
                continue
            try:
                ok = _execute_job(
                    job,
                    gpu=args.gpu,
                    out_root=out_root,
                    log_dir=log_dir,
                    env=env,
                    requested_min_free_mb=int(args.min_free_mb),
                    poll_sec=int(args.poll_sec),
                )
                if not ok:
                    failed += 1
                    skip_names.add(job.run_name)
            finally:
                _release_claim(claim)
        return 1 if failed else 0
    for job in assigned:
        run_dir = out_root / job.run_name
        if (run_dir / "summary.json").exists():
            print(f"SKIP {job.run_name}", flush=True)
            continue
        claim = _try_claim_job(lock_dir, run_dir, job.run_name, gpu=args.gpu)
        if claim is None:
            print(f"SKIP_CLAIMED {job.run_name}", flush=True)
            continue
        try:
            if not _execute_job(
                job,
                gpu=args.gpu,
                out_root=out_root,
                log_dir=log_dir,
                env=env,
                requested_min_free_mb=int(args.min_free_mb),
                poll_sec=int(args.poll_sec),
            ):
                failed += 1
        finally:
            _release_claim(claim)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
