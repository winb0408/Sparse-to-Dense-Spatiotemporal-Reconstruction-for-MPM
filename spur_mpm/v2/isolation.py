"""Runtime, storage, GPU, and import isolation guards for SPUR-MPM v2.

SPUR-MPM v2 shares the repository root with the frozen v1 archive
(``PUR-MPM``, E000-E027).  To guarantee physical and logical non-interference:

1. **Write-path isolation**: every v2 writer (trainer, evaluator, cache
   builder, figure/report generator) must pass its target directory through
   :func:`assert_v2_writable_path`, which refuses writes into any v1 directory,
   legacy source package, or symlink resolving into them.
2. **GPU hardware safety**: GPU 2 is hardware-unstable on this host
   (``PROJECT_PLAN_V2.md`` §5.4). :func:`resolve_v2_device` and
   :func:`select_safe_gpu` reject GPU 2 and refuse silent CPU fallback unless
   ``SPUR_ALLOW_CPU=1`` is explicitly set.
3. **Disk headroom check**: :func:`check_disk_headroom` inspects the actual
   backing filesystem (e.g., ``/data2`` behind ``runs_v2`` / ``cache_v2``)
   before launching training or caching.
4. **Static import isolation**: :func:`audit_v2_imports` verifies via AST
   parsing that no module under ``spur_mpm/v2`` imports legacy v1 modules from
   ``spur_mpm.*``.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch

__all__ = [
    "IsolationViolationError",
    "GpuSafetyError",
    "DiskSpaceError",
    "FORBIDDEN_GPU_INDICES",
    "ALLOWED_GPU_INDICES",
    "LEGACY_PROTECTED_DIRS",
    "LEGACY_PROTECTED_PREFIXES",
    "OVERRIDE_CPU_ENV",
    "repo_root",
    "v2_paths",
    "assert_v2_writable_path",
    "assert_safe_gpu_env",
    "resolve_v2_device",
    "query_gpu_free_mb",
    "select_safe_gpu",
    "check_disk_headroom",
    "audit_v2_imports",
]


class IsolationViolationError(RuntimeError):
    """Raised when v2 code attempts to write into a frozen v1 legacy path."""


class GpuSafetyError(RuntimeError):
    """Raised when a launch violates GPU safety rules (e.g., targeting GPU 2)."""


class DiskSpaceError(RuntimeError):
    """Raised when target storage lacks required free space."""


# Legacy hardware-faulty GPU 2 was physically removed from MUSE_new; current
# physical GPUs 0, 1, and 2 (former GPU 3) are all healthy and usable.  Keep
# the explicit ``forbidden`` parameter mechanism intact for future use.
FORBIDDEN_GPU_INDICES: frozenset[int] = frozenset()
ALLOWED_GPU_INDICES: tuple[int, ...] = (0, 1, 2)
OVERRIDE_CPU_ENV = "SPUR_ALLOW_CPU"

LEGACY_PROTECTED_DIRS: tuple[str, ...] = (
    "runs",
    "runs_holdout",
    "runs_dc",
    "archive",
    "data_local",
    "checkpoints_local",
    "reports/paper_structure_v1",
    "figures/paper_structure_v1",
    "tables/paper_structure_v1",
    "Project log",
    "spur_mpm/common",
    "spur_mpm/configs/experiments",
    "spur_mpm/data",
    "spur_mpm/experiments",
    "spur_mpm/figures",
    "spur_mpm/losses",
    "spur_mpm/metrics",
    "spur_mpm/models",
    "spur_mpm/physics",
    "spur_mpm/scripts",
    "spur_mpm/ssl",
    "spur_mpm/tests",
)

LEGACY_PROTECTED_PREFIXES: tuple[str, ...] = (
    "docs/PHASE1_",
    "docs/STRUCTURE_PAPER_V1_",
    "docs/RESULTS.md",
    "docs/evidence",
    "spur_mpm/train.py",
    "spur_mpm/evaluate.py",
    "spur_mpm/inference.py",
    "spur_mpm/device.py",
)


def repo_root() -> Path:
    """Return the SPUR-MPM repository root."""
    return Path(__file__).resolve().parents[2]


def v2_paths(root: Path | None = None) -> dict[str, Path]:
    """Canonical isolated v2 workspace paths."""
    base = Path(root).resolve() if root is not None else repo_root()
    return {
        "repo_root": base,
        "code": base / "spur_mpm" / "v2",
        "configs": base / "spur_mpm" / "configs" / "v2",
        "docs": base / "docs" / "v2_plan",
        "runs": base / "runs_v2",
        "cache": base / "cache_v2",
        "data": base / "data_v2",
        "reports": base / "reports" / "v2",
        "figures": base / "figures" / "v2",
    }


def _is_under(candidate: Path, protected: Path) -> bool:
    try:
        candidate.relative_to(protected)
        return True
    except ValueError:
        return False


def _norm_rel(path: Path, base: Path) -> str | None:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return None


def assert_v2_writable_path(
    target: str | Path,
    *,
    root: Path | None = None,
) -> Path:
    """Validate that ``target`` does not point into any frozen v1 path.

    Checks both the lexical repo-relative path and the symlink-resolved real
    path so a symlink inside ``runs_v2`` pointing back to ``runs/`` is caught.
    """
    base = Path(root).resolve() if root is not None else repo_root()
    raw = Path(target)
    if not raw.is_absolute():
        lexical = (base / raw)
    else:
        lexical = raw
    # Normalize '..' segments lexically without dereferencing symlinks yet
    lexical_norm = Path(os.path.normpath(str(lexical)))
    resolved = lexical.resolve(strict=False)

    for candidate in (lexical_norm, resolved):
        for rel_dir in LEGACY_PROTECTED_DIRS:
            prot_lex = Path(os.path.normpath(str(base / rel_dir)))
            prot_real = (base / rel_dir).resolve(strict=False)
            if _is_under(candidate, prot_lex) or _is_under(candidate, prot_real):
                raise IsolationViolationError(
                    f"SPUR-MPM v2 refused write to legacy v1 protected path: "
                    f"{target!s} (resolved={resolved}, protected={rel_dir!r}). "
                    f"Use runs_v2/, cache_v2/, reports/v2/, or figures/v2/ instead."
                )

        rel_str = _norm_rel(candidate, base)
        if rel_str is not None:
            for prefix in LEGACY_PROTECTED_PREFIXES:
                if rel_str == prefix or rel_str.startswith(prefix):
                    raise IsolationViolationError(
                        f"SPUR-MPM v2 refused write to legacy v1 protected path: "
                        f"{target!s} (matches protected prefix {prefix!r})."
                    )

    return lexical_norm


def _parse_cuda_visible_devices(env_val: str | None) -> list[int]:
    if env_val is None or env_val.strip() == "":
        return []
    out: list[int] = []
    for token in env_val.split(","):
        tok = token.strip()
        if not tok:
            continue
        try:
            out.append(int(tok))
        except ValueError:
            # UUID strings (GPU-xxxx) cannot be parsed as integer index; skip
            continue
    return out


def assert_safe_gpu_env(
    requested_device: str = "cuda",
    *,
    forbidden: Iterable[int] = FORBIDDEN_GPU_INDICES,
    cuda_visible_devices: str | None = None,
) -> None:
    """Reject any configuration or environment targeting a forbidden GPU."""
    bad = set(int(i) for i in forbidden)
    env_str = (
        os.environ.get("CUDA_VISIBLE_DEVICES")
        if cuda_visible_devices is None
        else cuda_visible_devices
    )
    visible_ids = _parse_cuda_visible_devices(env_str)
    bad_visible = sorted(bad.intersection(visible_ids))
    if bad_visible:
        raise GpuSafetyError(
            f"Refusing launch: CUDA_VISIBLE_DEVICES={env_str!r} exposes "
            f"forbidden GPU index(es) {bad_visible} (hardware-unstable on this host; "
            f"allowed indices: {list(ALLOWED_GPU_INDICES)})."
        )

    req = str(requested_device).strip()
    if req.startswith("cuda:"):
        try:
            idx = int(req.split(":", 1)[1])
        except ValueError as exc:
            raise GpuSafetyError(f"Malformed CUDA device string: {req!r}") from exc
        # When CUDA_VISIBLE_DEVICES is unset, cuda:<idx> maps directly to physical <idx>.
        # When CUDA_VISIBLE_DEVICES is set, map logical idx -> physical idx.
        if visible_ids:
            if idx < 0 or idx >= len(visible_ids):
                raise GpuSafetyError(
                    f"Requested {req!r} out of range for CUDA_VISIBLE_DEVICES={env_str!r}"
                )
            phys = visible_ids[idx]
        else:
            phys = idx
        if phys in bad:
            raise GpuSafetyError(
                f"Refusing launch: device {req!r} maps to forbidden physical GPU {phys} "
                f"(allowed: {list(ALLOWED_GPU_INDICES)})."
            )


def resolve_v2_device(
    cfg: dict | str,
    *,
    purpose: str = "v2_run",
    forbidden: Iterable[int] = FORBIDDEN_GPU_INDICES,
) -> torch.device:
    """Resolve compute device with GPU-2 ban and refusal of silent CPU fallback."""
    if isinstance(cfg, str):
        requested = cfg
    else:
        requested = str(cfg.get("run", {}).get("device", "cuda"))

    wants_cuda = requested.split(":")[0] == "cuda"
    if wants_cuda:
        assert_safe_gpu_env(requested, forbidden=forbidden)
        if not torch.cuda.is_available():
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
            if os.environ.get(OVERRIDE_CPU_ENV) != "1":
                raise SystemExit(
                    f"{purpose}: requested device={requested!r} but CUDA is unavailable "
                    f"(CUDA_VISIBLE_DEVICES={visible}). Refusing silent CPU fallback; "
                    f"set {OVERRIDE_CPU_ENV}=1 or run.device='cpu' if CPU is intended."
                )
            return torch.device("cpu")
        dev = torch.device(requested)
        # Double-check logical default device when CUDA_VISIBLE_DEVICES is unset
        if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
            resolved_idx = dev.index if dev.index is not None else torch.cuda.current_device()
            if resolved_idx in set(int(i) for i in forbidden):
                raise GpuSafetyError(
                    f"{purpose}: resolved physical GPU {resolved_idx} is forbidden."
                )
        return dev

    return torch.device(requested)


def query_gpu_free_mb(gpu_index: int, *, nvidia_smi: str = "nvidia-smi") -> int | None:
    """Query free memory (MiB) for a single physical GPU index, or None if unreadable."""
    try:
        listed = subprocess.run(
            [nvidia_smi, "-L"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if f"GPU {gpu_index}:" not in listed.stdout:
            return None
        res = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu_index),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode != 0:
            return None
        val = res.stdout.strip().splitlines()[0].strip()
        return int(val)
    except Exception:
        return None


def select_safe_gpu(
    need_mb: int = 8000,
    *,
    candidates: Iterable[int] = ALLOWED_GPU_INDICES,
    forbidden: Iterable[int] = FORBIDDEN_GPU_INDICES,
) -> int:
    """Pick the allowed GPU with the most free memory >= ``need_mb``."""
    bad = set(int(i) for i in forbidden)
    best_idx: int | None = None
    best_free = -1
    for idx in candidates:
        idx = int(idx)
        if idx in bad:
            continue
        free = query_gpu_free_mb(idx)
        if free is not None and free >= need_mb and free > best_free:
            best_idx = idx
            best_free = free
    if best_idx is None:
        raise GpuSafetyError(
            f"No safe GPU among {list(candidates)} (excluding {sorted(bad)}) "
            f"has at least {need_mb} MiB free."
        )
    return best_idx


@dataclass(frozen=True)
class DiskHeadroom:
    path: Path
    resolved_path: Path
    total_gb: float
    free_gb: float
    min_free_gb: float
    ok: bool


def check_disk_headroom(
    target: str | Path,
    *,
    min_free_gb: float = 5.0,
    strict: bool = False,
) -> DiskHeadroom:
    """Check free disk space on the filesystem hosting ``target``."""
    p = Path(target)
    probe = p.resolve(strict=False)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    total_gb = usage.total / (1024 ** 3)
    free_gb = usage.free / (1024 ** 3)
    ok = free_gb >= float(min_free_gb)
    info = DiskHeadroom(
        path=p,
        resolved_path=probe,
        total_gb=round(total_gb, 2),
        free_gb=round(free_gb, 2),
        min_free_gb=float(min_free_gb),
        ok=ok,
    )
    if strict and not ok:
        raise DiskSpaceError(
            f"Insufficient disk headroom at {probe} (for {p}): "
            f"{free_gb:.2f} GiB free < required {min_free_gb:.2f} GiB."
        )
    return info


def audit_v2_imports(v2_root: Path | None = None) -> list[str]:
    """Return any forbidden imports of legacy v1 ``spur_mpm.*`` inside ``spur_mpm/v2``.

    An empty list means ``spur_mpm/v2`` is 100% decoupled from v1 legacy code.
    """
    pkg = Path(v2_root).resolve() if v2_root is not None else (repo_root() / "spur_mpm" / "v2")
    violations: list[str] = []
    for py_file in sorted(pkg.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "spur_mpm" or (
                        name.startswith("spur_mpm.") and not name.startswith("spur_mpm.v2")
                    ):
                        violations.append(
                            f"{py_file.relative_to(pkg)}:{node.lineno}: import {name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0 and (
                    mod == "spur_mpm"
                    or (mod.startswith("spur_mpm.") and not mod.startswith("spur_mpm.v2"))
                ):
                    # Allow `from spur_mpm import v2` only
                    if mod == "spur_mpm" and all(a.name == "v2" for a in node.names):
                        continue
                    violations.append(
                        f"{py_file.relative_to(pkg)}:{node.lineno}: from {mod} import ..."
                    )
    return violations
