"""Multi-GPU safe queue runner for SPUR-MPM v2 Phase 1 MiniVess (70-Volume 5-Fold Expert GT).

Wave 1 (20 core runs: 4 arms x 5 folds, all 70 unseen volumes):
  - ad_recon_staggered_topo : SPUR-v2 Full (Staggered-YZ + AD-Recon-Struct + PG-DC + soft-clDice)
  - unet3d_l1_staggered     : Fair UNet3D-L1 comparator under Staggered-YZ
  - unet3d_l1_static        : Standard Static UNet3D-L1 comparator
  - ad_recon_static_topo    : Isolates Staggered-YZ vs Static on AD-Recon-Struct

Wave 2 (15 ablation + M=3 Deep Ensemble runs):
  - ad_recon_staggered_notopo (5 folds) : Isolates differentiable soft-clDice contribution
  - ad_recon_staggered_topo seeds s1, s2 (5 folds) : M=3 Deep Ensemble for U-Calib

Strictly enforces GPU 2 hardware ban via ``isolation.FORBIDDEN_GPU_INDICES``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from spur_mpm.v2.isolation import FORBIDDEN_GPU_INDICES, assert_v2_writable_path, v2_paths


@dataclass(frozen=True)
class MiniVessJob:
    wave: int
    arm: str
    fold: int
    seed: int
    overrides: tuple[str, ...]

    @property
    def run_name(self) -> str:
        return f"{self.arm}__f{self.fold}__s{self.seed}"


def build_minivess_job_list(
    wave: str = "1",
    *,
    updates: int = 3000,
    batch_size: int = 2,
    grad_accum: int = 4,
) -> list[MiniVessJob]:
    common = (
        "run.min_free_gb=2.0",
        f"train.optimizer_updates={updates}",
        f"train.warmup_updates={max(10, updates // 20)}",
        f"train.batch_size={batch_size}",
        f"train.grad_accum={grad_accum}",
        "train.val_every_updates=300",
        "train.ckpt_every_updates=500",
    )

    arm_specs: list[tuple[int, str, list[int], tuple[str, ...]]] = [
        # Wave 1: Core Gate-1 4-arm x 5-fold (20 runs)
        (
            1,
            "ad_recon_staggered_topo",
            [0],
            (
                "sampling.pattern=staggered_yz",
                "model.name=ad_recon_struct",
                "model.dc_mode=pg_soft",
                "model.pg_auto_calibrate=true",
                "loss.use_nll=true",
                "loss.w_grad=0.25",
                "loss.w_topo=0.25",
            ),
        ),
        (
            1,
            "unet3d_l1_staggered",
            [0],
            (
                "sampling.pattern=staggered_yz",
                "model.name=unet3d_l1",
                "model.base_channels=24",
                "loss.use_nll=false",
                "loss.w_miss=1.0",
                "loss.w_grad=0.0",
                "loss.w_topo=0.0",
            ),
        ),
        (
            1,
            "unet3d_l1_static",
            [0],
            (
                "sampling.pattern=static",
                "model.name=unet3d_l1",
                "model.base_channels=24",
                "loss.use_nll=false",
                "loss.w_miss=1.0",
                "loss.w_grad=0.0",
                "loss.w_topo=0.0",
            ),
        ),
        (
            1,
            "ad_recon_static_topo",
            [0],
            (
                "sampling.pattern=static",
                "model.name=ad_recon_struct",
                "model.dc_mode=pg_soft",
                "model.pg_auto_calibrate=true",
                "loss.use_nll=true",
                "loss.w_grad=0.25",
                "loss.w_topo=0.25",
            ),
        ),
        # Wave 2a (R1-05): Pure AD-Recon-Struct without soft-clDice (w_topo=0.0, 5 folds)
        (
            21,
            "ad_recon_staggered_notopo",
            [0],
            (
                "sampling.pattern=staggered_yz",
                "model.name=ad_recon_struct",
                "model.dc_mode=pg_soft",
                "model.pg_auto_calibrate=true",
                "loss.use_nll=true",
                "loss.w_grad=0.25",
                "loss.w_topo=0.0",
            ),
        ),
        # Wave 2b (R1-06): Decoupled frozen TrainPriorSegHead3D + light w_topo=0.025 (5 folds)
        (
            22,
            "ad_recon_staggered_frozen_seg_topo",
            [0],
            (
                "sampling.pattern=staggered_yz",
                "model.name=ad_recon_struct",
                "model.dc_mode=pg_soft",
                "model.pg_auto_calibrate=true",
                "loss.use_nll=true",
                "loss.w_grad=0.25",
                "loss.w_topo=0.025",
            ),
        ),
        # Wave 2c_notopo (R1-07): M=3 Deep Ensemble extra seeds if Arm A wins
        (
            23,
            "ad_recon_staggered_notopo",
            [1, 2],
            (
                "sampling.pattern=staggered_yz",
                "model.name=ad_recon_struct",
                "model.dc_mode=pg_soft",
                "model.pg_auto_calibrate=true",
                "loss.use_nll=true",
                "loss.w_grad=0.25",
                "loss.w_topo=0.0",
            ),
        ),
        # Wave 2c_frozen (R1-07): M=3 Deep Ensemble extra seeds if Arm B wins
        (
            24,
            "ad_recon_staggered_frozen_seg_topo",
            [1, 2],
            (
                "sampling.pattern=staggered_yz",
                "model.name=ad_recon_struct",
                "model.dc_mode=pg_soft",
                "model.pg_auto_calibrate=true",
                "loss.use_nll=true",
                "loss.w_grad=0.25",
                "loss.w_topo=0.025",
            ),
        ),
    ]

    wave_map = {
        "1": {1},
        "2a": {21},
        "2b": {22},
        "2ab": {21, 22},
        "2c_notopo": {23},
        "2c_frozen": {24},
        "all": {1, 21, 22},
    }
    allowed = wave_map[wave]
    paths = v2_paths()
    jobs: list[MiniVessJob] = []
    for w, arm, seeds, ov in arm_specs:
        if w not in allowed:
            continue
        for seed in seeds:
            for fold in (0, 1, 2, 3, 4):
                extra = ()
                if arm == "ad_recon_staggered_frozen_seg_topo":
                    seg_ck = paths["runs"] / f"phase1_minivess/frozen_train_prior_seg/fold_{fold}/best.pt"
                    extra = (f"loss.frozen_seg_head_ckpt={seg_ck}",)
                jobs.append(MiniVessJob(wave=w, arm=arm, fold=fold, seed=seed, overrides=common + ov + extra))
    return jobs


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True, help="Physical GPU index (0, 1, or 3; GPU 2 forbidden)")
    p.add_argument("--worker-idx", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--wave", choices=["1", "2a", "2b", "2ab", "2c_notopo", "2c_frozen", "all"], default="2ab")
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--out-root", type=Path, default=paths["runs"] / "phase1_minivess")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    if args.gpu in FORBIDDEN_GPU_INDICES:
        raise RuntimeError(f"GPU {args.gpu} is hardware-forbidden in SPUR-MPM v2!")

    out_root = assert_v2_writable_path(args.out_root)
    log_dir = assert_v2_writable_path(out_root / "_logs")
    out_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    all_jobs = build_minivess_job_list(
        args.wave, updates=args.updates, batch_size=args.batch_size, grad_accum=args.grad_accum
    )
    my_jobs = [j for i, j in enumerate(all_jobs) if i % args.num_workers == args.worker_idx]

    print(
        f"[GPU {args.gpu} | worker {args.worker_idx}/{args.num_workers}] "
        f"Assigned {len(my_jobs)}/{len(all_jobs)} MiniVess jobs (wave={args.wave}, updates={args.updates})",
        flush=True,
    )
    if args.dry_run:
        for j in my_jobs:
            print(f"  - W{j.wave} {j.run_name}")
        return 0

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    t0 = time.monotonic()
    completed = 0
    failed = 0
    for idx, job in enumerate(my_jobs, start=1):
        run_dir = out_root / job.run_name
        if (run_dir / "summary.json").exists():
            print(f"[{idx}/{len(my_jobs)}] SKIP already completed: {job.run_name}", flush=True)
            completed += 1
            continue

        cmd = [
            sys.executable,
            "-m",
            "spur_mpm.v2.train",
            "--base",
            "spur_mpm/configs/v2/base_struct.yaml",
            "--config",
            "spur_mpm/configs/v2/phase1_minivess.yaml",
            "--fold",
            str(job.fold),
            "--seed",
            str(job.seed),
            "--out-root",
            str(out_root),
            "--name",
            job.run_name,
            "--resume",
        ]
        for ov in job.overrides:
            cmd.extend(["--set", ov])

        log_path = log_dir / f"{job.run_name}.log"
        jt0 = time.monotonic()
        print(f"[{idx}/{len(my_jobs)}] START GPU{args.gpu} W{job.wave} {job.run_name} -> {log_path.name}", flush=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n=== START {job.run_name} on GPU {args.gpu} ===\n")
            lf.flush()
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)

        dt = time.monotonic() - jt0
        if proc.returncode == 0 and (run_dir / "summary.json").exists():
            completed += 1
            print(f"[{idx}/{len(my_jobs)}] DONE  GPU{args.gpu} {job.run_name} in {dt/60.0:.2f} min", flush=True)
        else:
            failed += 1
            print(
                f"[{idx}/{len(my_jobs)}] FAIL  GPU{args.gpu} {job.run_name} (rc={proc.returncode}, {dt/60.0:.2f} min) - see {log_path}",
                flush=True,
            )

    tot_min = (time.monotonic() - t0) / 60.0
    print(
        f"[GPU {args.gpu} | worker {args.worker_idx}/{args.num_workers}] FINISHED: "
        f"completed={completed}/{len(my_jobs)}, failed={failed}, elapsed={tot_min:.1f} min",
        flush=True,
    )
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
