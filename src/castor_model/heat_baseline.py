"""Core observed heat baseline, window sensitivity, and spatial regression benchmark for CASTOR."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from typing import Any, Sequence

import numpy as np

from castor_model.leak_guard import (
    DataLeakageError,
    assert_clean_feature_names,
    assert_disjoint_cities,
    assert_disjoint_group_folds,
    assert_unique_record_keys,
)
from castor_model.splits import assign_spatial_block_ids, make_spatial_group_kfold

# USGS Collection 2 Level-2 ST_B10 scaling constants
ST_B10_SCALE = 0.00341802
ST_B10_OFFSET_K = 149.0
KELVIN_ZERO_C = 273.15

# QA_PIXEL bit definitions (Landsat Collection 2)
QA_BIT_NAMES: dict[int, str] = {
    0: "fill",
    1: "dilated_cloud",
    2: "cirrus",
    3: "cloud",
    4: "cloud_shadow",
}

# Liang (2001) / TEDUH broadband shortwave albedo weights for Landsat 8/9 OLI SR
SR_SCALE = 0.0000275
SR_OFFSET = -0.2
ALBEDO_WEIGHTS: dict[str, float] = {
    "blue": 0.356,
    "red": 0.130,
    "nir08": 0.373,
    "swir16": 0.085,
    "swir22": 0.072,
}
ALBEDO_OFFSET = -0.0018
ALBEDO_DIVISOR = 1.016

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

# WGS84 ellipsoid constants
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_E = math.sqrt(WGS84_E2)


def geodesic_cell_area_m2(
    west: float, south: float, east: float, north: float
) -> float:
    """Exact WGS84 ellipsoidal quadrangle area in square meters for a lon/lat grid cell."""
    if east <= west or north <= south:
        raise ValueError(f"Invalid cell bounds: {(west, south, east, north)}")

    def _q(lat_deg: float) -> float:
        s = math.sin(math.radians(lat_deg))
        return s / (1.0 - WGS84_E2 * s * s) + (1.0 / (2.0 * WGS84_E)) * math.log(
            (1.0 + WGS84_E * s) / (1.0 - WGS84_E * s)
        )

    dlon = math.radians(east - west)
    return float(
        (WGS84_A * WGS84_A * (1.0 - WGS84_E2) / 2.0) * dlon * abs(_q(north) - _q(south))
    )


def st_b10_dn_to_celsius(
    dn: np.ndarray | float,
    scale: float = ST_B10_SCALE,
    offset_k: float = ST_B10_OFFSET_K,
    kelvin_zero_c: float = KELVIN_ZERO_C,
) -> np.ndarray | float:
    """Convert Landsat Collection 2 Level-2 ST_B10 digital numbers to degrees Celsius."""
    arr = np.asarray(dn, dtype=np.float64)
    out = arr * scale + offset_k - kelvin_zero_c
    return float(out) if np.ndim(dn) == 0 else out


def qa_pixel_bitmask(exclude_bits: Sequence[int] = (0, 1, 2, 3, 4)) -> int:
    """Build integer bitmask from QA_PIXEL bit positions."""
    mask = 0
    for bit in exclude_bits:
        mask |= 1 << int(bit)
    return mask


def mask_landsat_thermal(
    dn_lwir11: np.ndarray,
    qa_pixel: np.ndarray,
    nodata: float | int | None = 0,
    exclude_bits: Sequence[int] = (0, 1, 2, 3, 4),
) -> tuple[np.ndarray, np.ndarray]:
    """Return (valid_mask, lst_c_with_nan) after masking fill/missing values and QA_PIXEL bits."""
    dn = np.asarray(dn_lwir11, dtype=np.float64)
    qa = np.asarray(qa_pixel, dtype=np.uint32)
    if dn.shape != qa.shape:
        raise ValueError(f"Shape mismatch: lwir11 {dn.shape} vs qa_pixel {qa.shape}")

    valid = np.isfinite(dn) & (dn > 0)
    if nodata is not None and np.isfinite(nodata):
        valid &= dn != float(nodata)

    bits = qa_pixel_bitmask(exclude_bits)
    valid &= (qa & np.uint32(bits)) == 0

    lst_c = np.full(dn.shape, np.nan, dtype=np.float64)
    lst_c[valid] = dn[valid] * ST_B10_SCALE + ST_B10_OFFSET_K - KELVIN_ZERO_C
    return valid, lst_c


def explain_pixel_qa(
    dn_val: float | int | None,
    qa_val: int | None,
    nodata: float | int | None = 0,
    exclude_bits: Sequence[int] = (0, 1, 2, 3, 4),
    in_footprint: bool = True,
) -> dict[str, Any]:
    """Audit a single cell reading and list every QA or missing-data exclusion reason."""
    if not in_footprint:
        return {
            "valid": False,
            "lst_c": None,
            "dn_lwir11": None,
            "qa_pixel": None,
            "qa_binary": None,
            "exclusion_reasons": ["out_of_scene_footprint"],
        }

    reasons: list[str] = []
    dn_num = None if dn_val is None else float(dn_val)
    qa_int = None if qa_val is None else int(qa_val)

    if dn_num is None or not math.isfinite(dn_num) or dn_num <= 0:
        reasons.append("missing_or_zero_lwir11")
    elif (
        nodata is not None and math.isfinite(float(nodata)) and dn_num == float(nodata)
    ):
        reasons.append("nodata_lwir11")

    if qa_int is None:
        reasons.append("missing_qa_pixel")
    else:
        for bit in exclude_bits:
            if qa_int & (1 << int(bit)):
                label = QA_BIT_NAMES.get(int(bit), f"bit{bit}")
                reasons.append(f"qa_bit{bit}_{label}")

    valid = len(reasons) == 0
    lst_c = (
        round(float(st_b10_dn_to_celsius(dn_num)), 4)
        if valid and dn_num is not None
        else None
    )
    return {
        "valid": valid,
        "lst_c": lst_c,
        "dn_lwir11": int(round(dn_num))
        if dn_num is not None and math.isfinite(dn_num)
        else None,
        "qa_pixel": qa_int,
        "qa_binary": f"0b{qa_int:016b}" if qa_int is not None else None,
        "exclusion_reasons": reasons,
    }


def compute_landsat_albedo(
    sr_bands: dict[str, np.ndarray],
    qa_pixel: np.ndarray,
    exclude_bits: Sequence[int] = (0, 1, 2, 3, 4),
) -> np.ndarray:
    """Compute Liang (2001) / TEDUH broadband shortwave albedo on Landsat 8/9 C2 L2 optical bands."""
    qa = np.asarray(qa_pixel, dtype=np.uint32)
    bits = qa_pixel_bitmask(exclude_bits)
    valid = (qa & np.uint32(bits)) == 0

    total = np.zeros(qa.shape, dtype=np.float64)
    for band_name, weight in ALBEDO_WEIGHTS.items():
        if band_name not in sr_bands:
            raise KeyError(f"Missing required optical band for albedo: {band_name}")
        dn = np.asarray(sr_bands[band_name], dtype=np.float64)
        valid &= np.isfinite(dn) & (dn > 0)
        sr = dn * SR_SCALE + SR_OFFSET
        valid &= (sr >= 0.0) & (sr <= 1.0)
        total += sr * weight

    albedo = np.full(qa.shape, np.nan, dtype=np.float64)
    albedo[valid] = (total[valid] + ALBEDO_OFFSET) / ALBEDO_DIVISOR
    albedo[(albedo < 0.0) | (albedo > 1.0)] = np.nan
    return albedo


def pool_cell_observations(
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Pool valid readings across dates, handling same-day overlaps by averaging valid readings per date first."""
    by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_date[str(rec["date"])].append(rec)

    same_day_overlaps: list[dict[str, Any]] = []
    date_values: list[tuple[str, float]] = []
    counts_by_year: Counter[int] = Counter()
    counts_by_month: Counter[int] = Counter()
    counts_by_year_month: Counter[str] = Counter()
    vals_by_year: dict[int, list[float]] = defaultdict(list)

    for day in sorted(by_date):
        entries = by_date[day]
        valid_vals = [
            float(e["lst_c"])
            for e in entries
            if e.get("valid") and e.get("lst_c") is not None
        ]
        if len(entries) > 1:
            same_day_overlaps.append(
                {
                    "date": day,
                    "scene_ids": [str(e.get("scene_id", "")) for e in entries],
                    "n_scenes": len(entries),
                    "n_valid": len(valid_vals),
                    "combined_lst_c": round(float(np.mean(valid_vals)), 4)
                    if valid_vals
                    else None,
                }
            )
        if valid_vals:
            val = float(np.mean(valid_vals))
            date_values.append((day, val))
            yr = int(day[:4])
            mo = int(day[5:7])
            counts_by_year[yr] += 1
            counts_by_month[mo] += 1
            counts_by_year_month[f"{yr}-{mo:02d}"] += 1
            vals_by_year[yr].append(val)

    if not date_values:
        return {
            "n_valid_dates": 0,
            "pooled_median_c": None,
            "pooled_p95_c": None,
            "pooled_mean_c": None,
            "pooled_min_c": None,
            "pooled_max_c": None,
            "pooled_std_c": None,
            "yearly_medians_c": {},
            "median_of_yearly_medians_c": None,
            "counts_by_year": {},
            "counts_by_month": {},
            "counts_by_year_month": {},
            "same_day_overlaps": same_day_overlaps,
        }

    arr = np.array([v for _, v in date_values], dtype=np.float64)
    yearly_medians = {
        str(yr): round(float(np.median(vals)), 4)
        for yr, vals in sorted(vals_by_year.items())
    }
    med_of_yearly = float(np.median(list(yearly_medians.values())))
    return {
        "n_valid_dates": int(arr.size),
        "pooled_median_c": round(float(np.median(arr)), 4),
        "pooled_p95_c": round(float(np.percentile(arr, 95)), 4),
        "pooled_mean_c": round(float(np.mean(arr)), 4),
        "pooled_min_c": round(float(np.min(arr)), 4),
        "pooled_max_c": round(float(np.max(arr)), 4),
        "pooled_std_c": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 4),
        "yearly_medians_c": yearly_medians,
        "median_of_yearly_medians_c": round(med_of_yearly, 4),
        "counts_by_year": {str(k): int(v) for k, v in sorted(counts_by_year.items())},
        "counts_by_month": {
            f"{k:02d}": int(v) for k, v in sorted(counts_by_month.items())
        },
        "counts_by_year_month": dict(sorted(counts_by_year_month.items())),
        "same_day_overlaps": same_day_overlaps,
    }


def wri_local_90day_window(
    dates: Sequence[str],
    temps: Sequence[float | None],
    ref_years: Sequence[int],
    half_window_days: int = 45,
) -> dict[str, Any]:
    """Compute WRI-style local 90-day window centered on circular median hottest date across reference years."""
    by_year: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for d_str, t_val in zip(dates, temps, strict=True):
        if t_val is None or not math.isfinite(float(t_val)):
            continue
        yr = int(d_str[:4])
        if yr in ref_years:
            by_year[yr].append((d_str, float(t_val)))

    per_year_hottest: list[dict[str, Any]] = []
    common_doys: list[int] = []
    for yr in ref_years:
        rows = by_year.get(yr, [])
        if not rows:
            raise ValueError(f"No valid ERA5 daily temperatures for year {yr}")
        best_date, best_temp = max(rows, key=lambda x: x[1])
        dt = date.fromisoformat(best_date)
        # Map onto common non-leap reference year 2002 (Feb 29 -> Feb 28)
        mo, dy = dt.month, min(dt.day, 28) if dt.month == 2 else dt.day
        doy = (date(2002, mo, dy) - date(2002, 1, 1)).days + 1
        common_doys.append(doy)
        per_year_hottest.append(
            {
                "year": yr,
                "date": best_date,
                "temp_c": round(best_temp, 3),
                "doy_nonleap": doy,
            }
        )

    # Circular median on 365-day year minimizing sum of circular day distances (tie-break: earliest)
    def _circ_dist(a: int, b: int) -> int:
        diff = abs(a - b)
        return min(diff, 365 - diff)

    best_center_doy = min(
        range(1, 366),
        key=lambda cand: (sum(_circ_dist(cand, d) for d in common_doys), cand),
    )
    center_date = date(2002, 1, 1) + timedelta(days=best_center_doy - 1)
    start_ref = center_date - timedelta(days=half_window_days)
    end_ref = center_date + timedelta(days=half_window_days)
    wraps_year_boundary = start_ref.year < end_ref.year

    # Build inclusive set of (month, day) pairs covered by the window (handling leap Feb 29 if spanning Feb)
    md_set: set[tuple[int, int]] = set()
    cur = start_ref
    while cur <= end_ref:
        md_set.add((cur.month, cur.day))
        cur += timedelta(days=1)
    if (2, 28) in md_set and (3, 1) in md_set:
        md_set.add((2, 29))

    return {
        "ref_years": list(ref_years),
        "per_year_hottest": per_year_hottest,
        "median_hottest_doy_nonleap": int(best_center_doy),
        "median_hottest_mmdd": f"{center_date.month:02d}-{center_date.day:02d}",
        "window_start_mmdd": f"{start_ref.month:02d}-{start_ref.day:02d}",
        "window_end_mmdd": f"{end_ref.month:02d}-{end_ref.day:02d}",
        "half_window_days": int(half_window_days),
        "window_span_days": int((end_ref - start_ref).days + 1),
        "wraps_year_boundary": bool(wraps_year_boundary),
        "month_day_set": sorted(md_set),
    }


def date_in_mmdd_window(
    iso_date: str, month_day_set: Sequence[tuple[int, int]]
) -> bool:
    """Return True if an ISO YYYY-MM-DD date falls inside the (month, day) window."""
    dt = date.fromisoformat(iso_date[:10])
    return (dt.month, dt.day) in set(tuple(x) for x in month_day_set)


def parse_s2_scene_key(
    item_id: str, dt_str: str = "", mgrs_tile: str = ""
) -> tuple[str, str, str]:
    """Return (acquisition_key, tile_id, processing_sort_key) for Sentinel-2 deduplication."""
    m_pc = re.match(
        r"^(S2[ABC])_MSIL2A_(\d{8}T\d{6})_(R\d{3})_T([0-9A-Z]{5})_(\d{8}T\d{6})$",
        item_id,
    )
    if m_pc:
        sat, acq, orb, tile, proc = m_pc.groups()
        return f"{sat}_{acq}_{orb}", tile, proc
    m_aws = re.match(r"^(S2[ABC])_([0-9A-Z]{5})_(\d{8})_(\d+)_L2A$", item_id)
    if m_aws:
        sat, tile, acq_d, seq = m_aws.groups()
        return f"{sat}_{acq_d}", tile, f"{int(seq):06d}"
    return (dt_str[:19] or item_id), (mgrs_tile or "UNKNOWN"), item_id


def deduplicate_s2_scenes(
    scenes: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate Sentinel-2 scenes sharing the same acquisition and MGRS tile, keeping latest processing version."""
    groups: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for sc in scenes:
        acq_key, tile, proc_key = parse_s2_scene_key(
            str(sc.get("item_id", "")),
            str(sc.get("datetime", "")),
            str(sc.get("mgrs_tile", "")),
        )
        # Also deduplicate same date + same tile + same satellite even across PC vs AWS IDs
        date_only = str(sc.get("datetime", ""))[:10]
        sat = str(sc.get("item_id", ""))[:3]
        dedup_key = (f"{sat}_{date_only}" if date_only else acq_key, tile)
        groups[dedup_key].append((proc_key, dict(sc)))

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for _, items in sorted(groups.items()):
        items_sorted = sorted(items, key=lambda x: x[0], reverse=True)
        winner = items_sorted[0][1]
        kept.append(winner)
        for _, loser in items_sorted[1:]:
            dropped.append(
                {
                    "dropped_item_id": loser.get("item_id"),
                    "kept_item_id": winner.get("item_id"),
                    "datetime": loser.get("datetime"),
                    "mgrs_tile": loser.get("mgrs_tile"),
                    "reason": "duplicate_acquisition_older_processing_baseline",
                }
            )
    return kept, dropped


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
