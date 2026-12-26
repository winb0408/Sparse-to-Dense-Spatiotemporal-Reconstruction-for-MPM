"""Tests for SPUR-MPM v2 write-path, GPU, storage, and import isolation."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from spur_mpm.v2.isolation import (
    GpuSafetyError,
    IsolationViolationError,
    assert_safe_gpu_env,
    assert_v2_writable_path,
    audit_v2_imports,
    check_disk_headroom,
    resolve_v2_device,
    v2_paths,
)


@pytest.mark.parametrize(
    "bad_rel",
    [
        "runs/E027_literature_psf",
        "runs/new_v2_run",
        "archive/selfsup_v1/foo",
        "data_local/dryad_cache",
        "checkpoints_local/x.pt",
        "reports/paper_structure_v1/out.json",
        "figures/paper_structure_v1/fig.png",
        "tables/paper_structure_v1/t.csv",
        "spur_mpm/models/dual_prior_reconstructor.py",
        "spur_mpm/train.py",
        "docs/PHASE1_AUDIT.md",
        "docs/STRUCTURE_PAPER_V1_PLAN.md",
        "docs/RESULTS.md",
    ],
)
def test_refuses_writes_into_legacy_v1_paths(bad_rel: str):
    with pytest.raises(IsolationViolationError):
        assert_v2_writable_path(bad_rel)


def test_refuses_symlink_escaping_into_legacy_runs(tmp_path: Path):
    fake_repo = tmp_path / "repo"
    (fake_repo / "runs").mkdir(parents=True)
    (fake_repo / "runs_v2").mkdir(parents=True)
    sneaky = fake_repo / "runs_v2" / "backdoor"
    os.symlink(fake_repo / "runs", sneaky)

    with pytest.raises(IsolationViolationError):
        assert_v2_writable_path(sneaky / "out.pt", root=fake_repo)


@pytest.mark.parametrize(
    "good_rel",
    [
        "runs_v2/exp01",
        "cache_v2/manifest_v2.json",
        "reports/v2/phase1_summary.json",
        "figures/v2/fig1.pdf",
    ],
)
def test_allows_isolated_v2_output_paths(good_rel: str):
    p = assert_v2_writable_path(good_rel)
    assert p.is_absolute()


@pytest.mark.parametrize(
    "req,env",
    [
        ("cuda", "2"),
        ("cuda", "0,2"),
        ("cuda:2", ""),
        ("cuda:1", "0,2,3"),
    ],
)
def test_explicit_forbidden_gpu_is_rejected(req: str, env: str):
    with pytest.raises(GpuSafetyError):
        assert_safe_gpu_env(req, cuda_visible_devices=env, forbidden={2})


def test_allowed_gpus_pass_safety_check():
    assert_safe_gpu_env("cuda:0", cuda_visible_devices="0,1,2")
    assert_safe_gpu_env("cuda", cuda_visible_devices="2")
    assert_safe_gpu_env("cuda:2", cuda_visible_devices="")
    assert_safe_gpu_env("cuda:0", cuda_visible_devices="")


def test_refuses_silent_cpu_fallback(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.delenv("SPUR_ALLOW_CPU", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(SystemExit):
        resolve_v2_device({"run": {"device": "cuda"}}, purpose="unit_test")

    monkeypatch.setenv("SPUR_ALLOW_CPU", "1")
    dev = resolve_v2_device({"run": {"device": "cuda"}}, purpose="unit_test")
    assert dev.type == "cpu"


def test_zero_legacy_v1_imports_inside_v2():
    violations = audit_v2_imports()
    assert violations == [], f"Found forbidden v1 imports in spur_mpm/v2: {violations}"


def test_v2_heavy_directories_are_symlinked_off_ssd1():
    paths = v2_paths()
    for key in ("runs", "cache", "data"):
        p = paths[key]
        assert p.is_symlink(), f"{p} should be symlinked onto /data2 to protect /ssd1"
        resolved = p.resolve()
        assert str(resolved).startswith("/data2/"), f"{p} resolved to {resolved}, expected /data2/..."
        dh = check_disk_headroom(p, min_free_gb=5.0, strict=True)
        assert dh.ok
