"""Queue the Issue #6 Wave 1 Neurofinder training matrix.

GPU indices are physical indices; GPU 2 is rejected before any child process
is created.  Use one worker per GPU and let each worker run jobs serially.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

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


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--worker-idx", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--out-root", type=Path, default=paths["runs"] / "phase2_neurofinder")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--min-free-mb", type=int, default=6000, help="Do not launch a job until this physical GPU headroom is available")
    p.add_argument("--poll-sec", type=int, default=60)
    args = p.parse_args(argv)
    if args.gpu in FORBIDDEN_GPU_INDICES:
        raise RuntimeError("GPU 2 is forbidden by SPUR-MPM v2 isolation policy")
    out_root = assert_v2_writable_path(args.out_root)
    log_dir = assert_v2_writable_path(out_root / "_logs")
    out_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = build_wave1_jobs(updates=args.updates, batch_size=args.batch_size, grad_accum=args.grad_accum)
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
    failed = 0
    for job in assigned:
        run_dir = out_root / job.run_name
        if (run_dir / "summary.json").exists():
            print(f"SKIP {job.run_name}", flush=True)
            continue
        while (query_gpu_free_mb(args.gpu) or 0) < int(args.min_free_mb):
            free_mb = query_gpu_free_mb(args.gpu) or 0
            print(f"WAIT GPU{args.gpu}: free={free_mb} MiB < gate={args.min_free_mb} MiB", flush=True)
            time.sleep(max(5, int(args.poll_sec)))
        cmd = [sys.executable, "-m", "spur_mpm.v2.train", "--base", "spur_mpm/configs/v2/base_func.yaml", "--config", "spur_mpm/configs/v2/phase2_neurofinder.yaml", "--fold", "0", "--seed", str(job.seed), "--out-root", str(out_root), "--name", job.run_name, "--resume"]
        for override in job.overrides:
            cmd.extend(["--set", override])
        log_path = log_dir / f"{job.run_name}.log"
        proc = None
        for attempt in range(3):
            print(f"START GPU{args.gpu} {job.run_name} attempt={attempt + 1}", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\n=== attempt {attempt + 1} ===\n")
                proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
            if proc.returncode == 0 and (run_dir / "summary.json").exists():
                break
            log_text = log_path.read_text(encoding="utf-8", errors="replace")[-16_384:]
            oom = "out of memory" in log_text.lower() or "cuda error: out of memory" in log_text.lower()
            if not oom or attempt == 2:
                break
            print(f"OOM {job.run_name}; waiting before retry", flush=True)
            time.sleep(max(30, int(args.poll_sec)))
        if proc is None or proc.returncode != 0 or not (run_dir / "summary.json").exists():
            failed += 1
            print(f"FAIL {job.run_name}; see {log_path}", flush=True)
        else:
            print(f"DONE {job.run_name}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
