"""Temperature prediction errors and rank correlation."""

import numpy as np


def compute_regression_summary(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, signed bias (pred - obs), and R2."""
    y = np.asarray(truth, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    err = p - y
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"rmse_c": rmse, "mae_c": mae, "bias_c": bias, "r2": r2}


def spearman_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation (handles ties via average ranks)."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 3:
        return float("nan")

    def _rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        sorted_v = v[order]
        i = 0
        n = sorted_v.size
        while i < n:
            j = i + 1
            while j < n and sorted_v[j] == sorted_v[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_rank
            i = j
        return ranks

    rx = _rank(x)
    ry = _rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0 else float("nan")
