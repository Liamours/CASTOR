"""Spatial cross-validation and held-out temporal evaluation."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from castor_model.evaluation.leakage import (
    DataLeakageError,
    assert_clean_feature_names,
    assert_disjoint_cities,
    assert_disjoint_group_folds,
    assert_unique_record_keys,
)
from castor_model.evaluation.regression import (
    compute_regression_summary,
    spearman_rank_corr,
)
from castor_model.evaluation.splits import (
    assign_spatial_block_ids,
    make_spatial_group_kfold,
)

# TEDUH reference feature order & monotonic signs
REFERENCE_FEATURES: tuple[str, ...] = (
    "albedo",
    "ndvi",
    "ndbi",
    "ndwi",
    "tree_frac",
    "built_frac",
    "water_frac",
    "roof_frac",
    "bldg_h_mean",
    "elev_m",
    "dist_coast_km",
    "pop",
)
REFERENCE_MONOTONE: dict[str, int] = {
    "albedo": -1,
    "ndvi": -1,
    "ndbi": 1,
    "ndwi": 0,
    "tree_frac": -1,
    "built_frac": 1,
    "water_frac": -1,
    "roof_frac": 0,
    "bldg_h_mean": 0,
    "elev_m": 0,
    "dist_coast_km": 0,
    "pop": 0,
}

FORBIDDEN_COORD_TOKENS: tuple[str, ...] = (
    "lat",
    "lon",
    "latitude",
    "longitude",
    "x",
    "y",
    "x_m",
    "y_m",
    "easting",
    "northing",
    "row",
    "col",
)
FORBIDDEN_THERMAL_TOKENS: tuple[str, ...] = (
    "lwir",
    "st_b10",
    "b10",
    "lst",
    "trad",
    "urad",
    "drad",
)


def _fit_predict_nearest_cell(
    xy_train: np.ndarray,
    y_train: np.ndarray,
    xy_val: np.ndarray,
) -> np.ndarray:
    """1-NN spatial interpolation control fit strictly on training coordinates."""
    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(xy_train)
        _, idx = tree.query(xy_val, k=1)
        return np.asarray(y_train[idx], dtype=np.float64)
    except ImportError:
        # Chunked pure-NumPy fallback for offline unit tests without scipy
        preds = np.empty(xy_val.shape[0], dtype=np.float64)
        chunk = 512
        for start in range(0, xy_val.shape[0], chunk):
            end = min(start + chunk, xy_val.shape[0])
            diff = xy_val[start:end, None, :] - xy_train[None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            preds[start:end] = y_train[np.argmin(d2, axis=1)]
        return preds


def _fit_predict_ols(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
) -> np.ndarray:
    """Ordinary least squares fit strictly on training fold (with train-only median imputation if needed)."""
    med = np.nanmedian(x_train, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    xt = np.where(np.isfinite(x_train), x_train, med)
    xv = np.where(np.isfinite(x_val), x_val, med)
    design_t = np.column_stack([np.ones(xt.shape[0], dtype=np.float64), xt])
    design_v = np.column_stack([np.ones(xv.shape[0], dtype=np.float64), xv])
    coef, _, _, _ = np.linalg.lstsq(design_t, y_train, rcond=None)
    return design_v @ coef


def _fit_predict_lightgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    feature_names: Sequence[str],
    lgb_params: dict[str, Any],
    num_boost_round: int = 600,
) -> tuple[np.ndarray, float]:
    """Fit TEDUH-matched monotonic LightGBM on train_idx only and check monotonic sign compliance."""
    import lightgbm as lgb  # type: ignore

    constraints = [REFERENCE_MONOTONE.get(name, 0) for name in feature_names]
    params = dict(lgb_params)
    params["monotone_constraints"] = constraints
    params.setdefault("verbose", -1)

    dtrain = lgb.Dataset(
        x_train,
        label=y_train,
        feature_name=list(feature_names),
        params={"monotone_constraints": constraints},
    )
    booster = lgb.train(params, dtrain, num_boost_round=int(num_boost_round))
    pred_val = np.asarray(booster.predict(x_val), dtype=np.float64)

    # Verify monotonicity contract on up to 250 validation probes
    n_probe = min(250, x_val.shape[0])
    probe = x_val[:n_probe].copy()
    base = pred_val[:n_probe]
    violations = 0
    checks = 0
    for j, name in enumerate(feature_names):
        sign = REFERENCE_MONOTONE.get(name, 0)
        if sign == 0:
            continue
        mod = probe.copy()
        mod[:, j] = np.clip(mod[:, j] + 0.2, 0.0, 1.0)
        pred_mod = np.asarray(booster.predict(mod), dtype=np.float64)
        if sign < 0:
            violations += int(np.sum(pred_mod > base + 1e-7))
        else:
            violations += int(np.sum(pred_mod < base - 1e-7))
        checks += n_probe
    viol_rate = float(violations / checks) if checks > 0 else 0.0
    return pred_val, viol_rate


def aggregate_fold_results(
    fold_records: Sequence[dict[str, Any]], oof_truth: np.ndarray, oof_pred: np.ndarray
) -> dict[str, Any]:
    """Summarize fold means, std, min, max, and pooled out-of-fold metrics."""
    summary: dict[str, Any] = {
        "n_folds": len(fold_records),
        "folds": list(fold_records),
    }
    for key in ("rmse_c", "mae_c", "bias_c", "r2"):
        vals = [float(f[key]) for f in fold_records]
        summary[key] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }
    oof = compute_regression_summary(oof_truth, oof_pred)
    summary["oof"] = {k: round(v, 4) for k, v in oof.items()}
    return summary


def evaluate_spatial_benchmark(
    x_features: np.ndarray,
    y_target: np.ndarray,
    x_meters: np.ndarray,
    y_meters: np.ndarray,
    cell_ids: Sequence[Any],
    feature_names: Sequence[str],
    city_id: str,
    block_m: float = 1000.0,
    n_folds: int = 5,
    lgb_params: dict[str, Any] | None = None,
    num_boost_round: int = 600,
    run_lightgbm: bool = True,
) -> dict[str, Any]:
    """Run leak-checked 5-fold spatial block CV comparing 1-NN, OLS, and monotonic LightGBM."""
    assert_clean_feature_names(
        feature_names=feature_names,
        target_column="lst_c",
        forbidden_coordinate_tokens=FORBIDDEN_COORD_TOKENS,
        forbidden_thermal_tokens=FORBIDDEN_THERMAL_TOKENS,
        allow_coordinates=False,
    )
    assert_unique_record_keys([(city_id, cid) for cid in cell_ids])

    x_arr = np.asarray(x_features, dtype=np.float64)
    y_arr = np.asarray(y_target, dtype=np.float64)
    xy = np.column_stack(
        [np.asarray(x_meters, dtype=np.float64), np.asarray(y_meters, dtype=np.float64)]
    )

    block_ids = assign_spatial_block_ids(
        xy[:, 0], xy[:, 1], block_size_m=float(block_m)
    )
    folds = make_spatial_group_kfold(block_ids, n_splits=int(n_folds))
    assert_disjoint_group_folds(block_ids, folds)

    models_to_run = ["nearest_observed_training_cell", "ordinary_least_squares"]
    if run_lightgbm:
        models_to_run.append("lightgbm")

    results: dict[str, Any] = {
        "city": city_id,
        "n_cells": int(y_arr.size),
        "n_blocks": int(np.unique(block_ids).size),
        "block_m": float(block_m),
        "n_folds": int(n_folds),
        "features": list(feature_names),
        "models": {},
    }

    for model_name in models_to_run:
        fold_recs: list[dict[str, Any]] = []
        oof_pred = np.full(y_arr.shape, np.nan, dtype=np.float64)
        viol_rates: list[float] = []
        for f_idx, (tr, va) in enumerate(folds):
            if model_name == "nearest_observed_training_cell":
                pred = _fit_predict_nearest_cell(xy[tr], y_arr[tr], xy[va])
            elif model_name == "ordinary_least_squares":
                pred = _fit_predict_ols(x_arr[tr], y_arr[tr], x_arr[va])
            elif model_name == "lightgbm":
                if lgb_params is None:
                    raise ValueError("lgb_params required when run_lightgbm=True")
                pred, vr = _fit_predict_lightgbm(
                    x_arr[tr],
                    y_arr[tr],
                    x_arr[va],
                    feature_names,
                    lgb_params,
                    num_boost_round,
                )
                viol_rates.append(vr)
            else:
                raise ValueError(f"Unknown model: {model_name}")
            oof_pred[va] = pred
            m = compute_regression_summary(y_arr[va], pred)
            fold_recs.append(
                {
                    "fold": f_idx,
                    "n_train": int(tr.size),
                    "n_val": int(va.size),
                    **{k: round(v, 4) for k, v in m.items()},
                }
            )
        model_out = aggregate_fold_results(fold_recs, y_arr, oof_pred)
        if viol_rates:
            model_out["monotonic_violation_rate_max"] = round(float(max(viol_rates)), 6)
        results["models"][model_name] = model_out

    return results


def evaluate_retrospective(
    hist_medians_by_horizon: dict[str, np.ndarray],
    observed: np.ndarray,
    hist_max_year: int,
    eval_year: int,
    stable_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare historical medians with held-out observations."""
    if hist_max_year >= eval_year:
        raise DataLeakageError(
            f"Temporal leakage: historical max year {hist_max_year} >= eval year {eval_year}"
        )

    target_values = np.asarray(observed, dtype=np.float64)
    out: dict[str, Any] = {
        "hist_max_year": int(hist_max_year),
        "eval_year": int(eval_year),
        "horizons": {},
    }

    for label, h_arr in hist_medians_by_horizon.items():
        h = np.asarray(h_arr, dtype=np.float64)
        valid = np.isfinite(h) & np.isfinite(target_values)
        if int(valid.sum()) < 10:
            out["horizons"][label] = {
                "n_common_cells": int(valid.sum()),
                "status": "insufficient_overlap",
            }
            continue
        m_all = compute_regression_summary(target_values[valid], h[valid])
        rho_all = spearman_rank_corr(target_values[valid], h[valid])
        # Top-decile hotspot overlap
        q90_obs = np.percentile(target_values[valid], 90)
        q90_his = np.percentile(h[valid], 90)
        top_obs = target_values[valid] >= q90_obs
        top_his = h[valid] >= q90_his
        top10_recall = float(np.sum(top_obs & top_his) / max(1, int(np.sum(top_obs))))
        entry: dict[str, Any] = {
            "n_common_cells": int(valid.sum()),
            "all_cells": {
                **{k: round(v, 4) for k, v in m_all.items()},
                "spearman_rho": round(rho_all, 4),
                "top_decile_overlap": round(top10_recall, 4),
            },
        }
        if stable_mask is not None:
            sm = np.asarray(stable_mask, dtype=bool)
            vs = valid & sm
            vc = valid & (~sm)
            if int(vs.sum()) >= 10:
                ms = compute_regression_summary(target_values[vs], h[vs])
                entry["stable_land_subset"] = {
                    "n_cells": int(vs.sum()),
                    **{k: round(v, 4) for k, v in ms.items()},
                    "spearman_rho": round(
                        spearman_rank_corr(target_values[vs], h[vs]), 4
                    ),
                }
            if int(vc.sum()) >= 10:
                mc = compute_regression_summary(target_values[vc], h[vc])
                entry["changed_land_subset"] = {
                    "n_cells": int(vc.sum()),
                    **{k: round(v, 4) for k, v in mc.items()},
                    "spearman_rho": round(
                        spearman_rank_corr(target_values[vc], h[vc]), 4
                    ),
                }
        out["horizons"][label] = entry
    return out


def assert_loco_disjoint(train_cities: Sequence[str], test_city: str) -> None:
    """Explicit leave-one-city-out disjointness check."""
    assert_disjoint_cities(train_cities, [test_city])
