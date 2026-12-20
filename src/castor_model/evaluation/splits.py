"""Deterministic spatial block cross-validation and yearly expanding-window splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from castor_model.evaluation.leakage import (
    assert_disjoint_group_folds,
    assert_expanding_window_order,
)


@dataclass(frozen=True)
class ExpandingWindowSplit:
    """Indices and year boundaries for train <= y-2, val == y-1, refit <= y-1, test == y."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    refit_idx: np.ndarray
    test_idx: np.ndarray
    val_year: int
    test_year: int


def assign_spatial_block_ids(
    x_meters: np.ndarray, y_meters: np.ndarray, block_size_m: float = 1000.0
) -> np.ndarray:
    """Assign each grid cell to a deterministic square spatial block ID in projected meters."""
    if block_size_m <= 0:
        raise ValueError("block_size_m must be positive")
    bx = np.floor((x_meters - float(np.min(x_meters))) / block_size_m).astype(np.int64)
    by = np.floor((y_meters - float(np.min(y_meters))) / block_size_m).astype(np.int64)
    stride = int(np.max(bx)) + 1
    return by * stride + bx


def make_spatial_group_kfold(
    block_ids: np.ndarray, n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Balanced deterministic GroupKFold assigning largest spatial blocks to lightest folds."""
    unique_blocks, counts = np.unique(block_ids, return_counts=True)
    if unique_blocks.size < n_splits:
        raise ValueError(
            f"Need at least {n_splits} spatial blocks, found {unique_blocks.size}"
        )

    order = np.lexsort((unique_blocks, -counts))
    sorted_blocks = unique_blocks[order]
    sorted_counts = counts[order]

    fold_totals = np.zeros(n_splits, dtype=np.int64)
    block_to_fold: dict[int, int] = {}
    for blk, cnt in zip(sorted_blocks, sorted_counts, strict=True):
        target_fold = int(np.argmin(fold_totals))
        block_to_fold[int(blk)] = target_fold
        fold_totals[target_fold] += int(cnt)

    row_folds = np.array([block_to_fold[int(b)] for b in block_ids], dtype=np.int64)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_id in range(n_splits):
        val_idx = np.flatnonzero(row_folds == fold_id)
        train_idx = np.flatnonzero(row_folds != fold_id)
        folds.append((train_idx, val_idx))

    assert_disjoint_group_folds(block_ids, folds)
    return folds


def make_expanding_year_split(years: np.ndarray) -> ExpandingWindowSplit:
    """Build yearly expanding-window split: train <= y-2, val == y-1, refit <= y-1, test == y."""
    unique_years = sorted(int(y) for y in np.unique(years))
    if len(unique_years) < 3:
        raise ValueError(
            f"Expanding-window split needs at least 3 distinct years, got {unique_years}"
        )
    test_year = unique_years[-1]
    val_year = unique_years[-2]

    train_idx = np.flatnonzero(years < val_year)
    val_idx = np.flatnonzero(years == val_year)
    refit_idx = np.flatnonzero(years <= val_year)
    test_idx = np.flatnonzero(years == test_year)

    assert_expanding_window_order(years, train_idx, val_idx, refit_idx, test_idx)
    return ExpandingWindowSplit(
        train_idx=train_idx,
        val_idx=val_idx,
        refit_idx=refit_idx,
        test_idx=test_idx,
        val_year=val_year,
        test_year=test_year,
    )
