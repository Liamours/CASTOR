"""Pre-run data leakage guards enforced before training or evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


class DataLeakageError(RuntimeError):
    """Raised when a feature set, split, or key violates an audited leakage guard."""


def assert_clean_feature_names(
    feature_names: Sequence[str],
    target_column: str,
    forbidden_coordinate_tokens: Sequence[str],
    forbidden_thermal_tokens: Sequence[str],
    allow_coordinates: bool = False,
) -> None:
    """Verify no target, thermal, or coordinate columns leak into model inputs."""
    if not feature_names:
        raise DataLeakageError("Feature list is empty")
    if len(set(feature_names)) != len(feature_names):
        raise DataLeakageError("Duplicate column names detected in feature list")

    target_lower = target_column.lower()
    coord_tokens = tuple(tok.lower() for tok in forbidden_coordinate_tokens)
    thermal_tokens = tuple(tok.lower() for tok in forbidden_thermal_tokens)

    for col in feature_names:
        col_lower = col.lower()
        if col_lower == target_lower:
            raise DataLeakageError(f"Target column leaked into features: {col}")
        for tok in thermal_tokens:
            if (
                col_lower == tok
                or f"_{tok}" in col_lower
                or f"{tok}_" in col_lower
                or col_lower.startswith(tok)
            ):
                raise DataLeakageError(
                    f"Same-day thermal token '{tok}' leaked into feature: {col}"
                )
        if not allow_coordinates:
            for tok in coord_tokens:
                if (
                    col_lower == tok
                    or col_lower.endswith(f"_{tok}")
                    or col_lower.startswith(f"{tok}_")
                ):
                    raise DataLeakageError(
                        f"Coordinate token '{tok}' leaked into feature: {col}"
                    )


def assert_disjoint_group_folds(
    groups: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]]
) -> None:
    """Verify every spatial fold holds completely disjoint spatial block IDs."""
    if not folds:
        raise DataLeakageError("Spatial folds sequence is empty")
    for idx, (train_idx, val_idx) in enumerate(folds):
        if len(train_idx) == 0 or len(val_idx) == 0:
            raise DataLeakageError(
                f"Fold {idx} has an empty train or validation partition"
            )
        overlap_idx = np.intersect1d(train_idx, val_idx)
        if overlap_idx.size > 0:
            raise DataLeakageError(
                f"Fold {idx} shares {overlap_idx.size} row indices between train and val"
            )
        overlap_groups = np.intersect1d(groups[train_idx], groups[val_idx])
        if overlap_groups.size > 0:
            raise DataLeakageError(
                f"Fold {idx} leaks {overlap_groups.size} spatial blocks across train and val"
            )


def assert_expanding_window_order(
    years: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    refit_idx: np.ndarray,
    test_idx: np.ndarray,
) -> None:
    """Verify strict chronological separation: train <= y-2, val == y-1, refit <= y-1, test == y."""
    for label, part in (
        ("train", train_idx),
        ("val", val_idx),
        ("refit", refit_idx),
        ("test", test_idx),
    ):
        if part.size == 0:
            raise DataLeakageError(
                f"Temporal expanding-window partition '{label}' is empty"
            )
    if int(np.max(years[train_idx])) >= int(np.min(years[val_idx])):
        raise DataLeakageError(
            "Temporal leakage: train years overlap or exceed validation years"
        )
    if int(np.max(years[refit_idx])) >= int(np.min(years[test_idx])):
        raise DataLeakageError(
            "Temporal leakage: refit years overlap or exceed test years"
        )
    if np.intersect1d(refit_idx, test_idx).size > 0:
        raise DataLeakageError("Temporal leakage: refit and test indices overlap")


def assert_disjoint_cities(
    train_cities: Iterable[str], test_cities: Iterable[str]
) -> None:
    """Verify cross-city transfer evaluation holds strictly disjoint city IDs."""
    overlap = set(train_cities).intersection(set(test_cities))
    if overlap:
        raise DataLeakageError(f"Cross-city leakage: shared cities {sorted(overlap)}")


def assert_unique_record_keys(keys: Sequence[tuple[Any, ...]]) -> None:
    """Verify no duplicate (city, cell_id, year) records exist before splitting."""
    if len(keys) != len(set(keys)):
        dup_count = len(keys) - len(set(keys))
        raise DataLeakageError(
            f"Found {dup_count} duplicate observation keys prior to splitting"
        )
