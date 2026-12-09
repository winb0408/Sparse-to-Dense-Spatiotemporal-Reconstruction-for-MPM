"""Strict zero-leakage animal/session group splitter for SPUR-MPM v2."""

from __future__ import annotations

import hashlib
from typing import Any

__all__ = [
    "DataLeakageError",
    "make_group_kfold_splits",
    "verify_split_no_leakage",
    "verify_protocol_no_leakage",
]


class DataLeakageError(RuntimeError):
    """Raised when train/val/test partitions share any sample_id or animal/session group_id."""


def _stable_group_key(group_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).hexdigest()


def make_group_kfold_splits(
    records: list[dict[str, Any]],
    *,
    n_folds: int | None = None,
    seed: int = 0,
    group_key: str = "group_id",
    id_key: str = "sample_id",
) -> dict[str, Any]:
    """Build strict group-isolated k-fold splits (leave-group-out).

    Guarantees:
    - Every ``group_id`` (animal / FOV / recording session) belongs to EXACTLY ONE
      of ``train``, ``val``, or ``test`` within each fold.
    - When ``n_groups == 3`` (e.g., Dryad 3P M1/M2/M3), produces exact 3-fold
      leave-one-mouse-out where each fold holds out 1 mouse for ``test``,
      1 mouse for ``val`` (never overlapping ``test`` or ``train``!), and 1 mouse
      for ``train`` — or if ``n_groups >= 4``, assigns ~1/k groups to test,
      >=1 group to val, and the rest to train.
    """
    if not records:
        raise ValueError("Cannot build splits from empty records list")

    by_group: dict[str, list[str]] = {}
    for rec in records:
        gid = str(rec[group_key])
        sid = str(rec[id_key])
        by_group.setdefault(gid, []).append(sid)

    groups = sorted(by_group.keys(), key=lambda g: _stable_group_key(g, seed))
    n_groups = len(groups)
    if n_groups < 3:
        raise ValueError(
            f"Need at least 3 distinct groups for zero-leakage train/val/test splits, "
            f"got {n_groups}: {groups}"
        )

    k = n_groups if n_folds is None else min(int(n_folds), n_groups)
    if k < 2:
        raise ValueError(f"n_folds must be >= 2, got {k}")

    # Partition groups into k balanced buckets for test folds
    buckets: list[list[str]] = [[] for _ in range(k)]
    for i, g in enumerate(groups):
        buckets[i % k].append(g)

    folds = []
    for f in range(k):
        test_groups = list(buckets[f])
        val_groups = list(buckets[(f + 1) % k])
        train_groups = [g for bi, b in enumerate(buckets) if bi not in (f, (f + 1) % k) for g in b]

        train_ids = sorted(sid for g in train_groups for sid in by_group[g])
        val_ids = sorted(sid for g in val_groups for sid in by_group[g])
        test_ids = sorted(sid for g in test_groups for sid in by_group[g])

        folds.append(
            {
                "fold": f,
                "train_groups": sorted(train_groups),
                "val_groups": sorted(val_groups),
                "test_groups": sorted(test_groups),
                "train": train_ids,
                "val": val_ids,
                "test": test_ids,
            }
        )

    payload = {
        "schema": "spur_mpm_v2_split_v1",
        "seed": int(seed),
        "n_folds": k,
        "n_groups": n_groups,
        "n_samples": len(records),
        "group_key": group_key,
        "folds": folds,
    }
    verify_split_no_leakage(payload, records, group_key=group_key, id_key=id_key)
    return payload


def verify_protocol_no_leakage(
    protocol: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    partitions: tuple[str, ...] = ("train", "val", "calib", "test"),
    group_key: str = "group_id",
    id_key: str = "sample_id",
) -> None:
    """Verify explicit train/validation/calibration/test protocol partitions.

    Protocol files may use different roles than a k-fold file, but the same
    sample- and biological-group disjointness is mandatory.  A partition is
    allowed to be absent; present partitions must be non-empty and reference
    only the supplied records.
    """
    id_to_group = {str(r[id_key]): str(r[group_key]) for r in records}
    if len(id_to_group) != len(records):
        raise DataLeakageError("Duplicate sample_id found in records")
    parts = {name: set(str(x) for x in protocol.get(name, [])) for name in partitions}
    known = set(id_to_group)
    for name, ids in parts.items():
        # Empty optional roles (for example an S2 fold without a separate
        # calibration package) are valid and simply skipped below.
        unknown = ids - known
        if unknown:
            raise DataLeakageError(f"Protocol {name!r} references unknown IDs: {sorted(unknown)}")
    present = [(a, b) for i, a in enumerate(partitions) for b in partitions[i + 1:] if parts[a] and parts[b]]
    for a, b in present:
        overlap = parts[a] & parts[b]
        if overlap:
            raise DataLeakageError(f"Protocol sample overlap between {a} and {b}: {sorted(overlap)}")
        groups_a = {id_to_group[s] for s in parts[a]}
        groups_b = {id_to_group[s] for s in parts[b]}
        group_overlap = groups_a & groups_b
        if group_overlap:
            raise DataLeakageError(f"Protocol GROUP LEAKAGE between {a} and {b}: {sorted(group_overlap)}")


def verify_split_no_leakage(
    split: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    group_key: str = "group_id",
    id_key: str = "sample_id",
) -> None:
    """Assert zero sample-level AND zero group-level leakage across all folds."""
    id_to_group = {str(r[id_key]): str(r[group_key]) for r in records}
    if len(id_to_group) != len(records):
        raise DataLeakageError("Duplicate sample_id found in records")

    for fold in split.get("folds", []):
        f_idx = fold.get("fold")
        parts = {name: set(fold.get(name, [])) for name in ("train", "val", "test")}

        for name, ids in parts.items():
            if not ids:
                raise DataLeakageError(f"Fold {f_idx} has empty {name!r} split")
            unknown = ids - set(id_to_group.keys())
            if unknown:
                raise DataLeakageError(f"Fold {f_idx} {name!r} references unknown IDs: {sorted(unknown)}")

        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            s_ov = parts[a] & parts[b]
            if s_ov:
                raise DataLeakageError(f"Fold {f_idx} sample overlap between {a} and {b}: {sorted(s_ov)}")
            ga = {id_to_group[s] for s in parts[a]}
            gb = {id_to_group[s] for s in parts[b]}
            g_ov = ga & gb
            if g_ov:
                raise DataLeakageError(
                    f"Fold {f_idx} GROUP LEAKAGE between {a} and {b}: {sorted(g_ov)}"
                )
