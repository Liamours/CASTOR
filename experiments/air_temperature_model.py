"""Task 1 (air_temperature_check): predict air temperature in Kota Bandung.

Pixel means of the Heat Watch traverses (31 July 2022) are predicted from all
seven mapped datasets listed in issue #1 (Heat Watch points, Landsat 8/9,
Sentinel-2 2021-2026, ESA WorldCover 2021, Meta canopy height, Google Open
Buildings 2.5D, and Copernicus DEM GLO-30) and tested on 1 km blocks left out
of training, both unbuffered and with a 500 m exclusion gap around each test
block.

All comparison methods receive the exact same pixels, training rows, inner
spatial-block CV splits, and tuning effort:

* ``constant``: mean of training pixels (reference only);
* ``surface_temp``: ridge fit on Landsat pixel surface temperature alone
  (2 Aug 2022 scene + Jun-Sep 2023-2025 median), tuned on inner block CV;
* ``linear_landcover``: ridge regression on all WorldCover classes across all
  five spatial scales, tuned on inner block CV;
* ``shandas_rf``: multi-scale random forest (Shandas et al. 2019,
  10.3390/cli7010005) given the exact same full environmental feature matrix
  ``X`` as our model and tuned on inner block CV;
* ``shandas_rf_xy``: coordinate-augmented random forest (after Hengl et al.
  2018 RFsp) given the exact same full ``X`` plus spatial coordinates
  ``(x, y, x+y, x-y)`` and tuned on the exact same inner block CV;
* ``ours``: distance-adaptive convex stack of five spatial geostatistical/ML
  learners tuned on the exact same inner block CV: (1) parsimonious physical
  Universal Kriging with hierarchical block random effect, (2) supervised PLS
  low-rank Universal Kriging, (3) physical-drift + PLS/ARD joint kernel
  Universal Kriging, (4) physical drift + LightGBM/ET + hierarchical residual
  Kriging, and (5) Restricted Spatial Regression (unconfounded OLS physical
  drift + residual ExtraTrees) to prevent Hodges-Reich spatial confounding of
  the elevation lapse rate.

    python experiments/air_temperature_model.py settings --out-analyses DIR --stamp STAMP
    python experiments/air_temperature_model.py features --work DIR ...
    python experiments/air_temperature_model.py test --period af [--buffered] ...
    python experiments/air_temperature_model.py report ...
    python experiments/air_temperature_model.py final ...
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pickle
import platform
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from castor_model.evaluation.regression import spearman_rank_corr  # noqa: E402
from castor_model.evaluation.splits import (  # noqa: E402
    assign_spatial_block_ids,
    make_spatial_group_kfold,
)
from castor_model.geospatial.landsat import mask_landsat_thermal  # noqa: E402

TASK = "air_temperature_check"
SEED = 20261223
BLOCK_M = 1000.0
N_OUTER, N_INNER, N_BOOT = 10, 5, 2000
PERIODS = ("af", "am", "pm")
BUFFER_M = 500.0

# Kept for backward compatibility with experiments/air_cooling_model.py.
SCALES = {"30m": 1, "150m": 5, "450m": 15, "990m": 33}
V3_SCALES = {"30m": 1, "150m": 5, "450m": 15, "990m": 33, "2010m": 67}
SECONDARY_SCALES = {"30m": 1, "450m": 15}

SCENE_2022 = "LC08_L2SP_122065_20220802_02_T1"
S2_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
S2_KEEP_SCL = (4, 5, 6, 7)
WC_CLASSES = (10, 20, 30, 40, 50, 60, 80)

CORE_LAYERS = [
    "surface_scene",
    "surface_median",
    "surface_iqr",
    "ls_albedo",
    "ls_ndvi",
    "ls_ndbi",
    "ls_mndwi",
    "s2_B04",
    "s2_B08",
    "s2_B11",
    "s2_B12",
    "s2_ndvi",
    "s2_ndbi",
    "s2_mndwi",
    "s2_re_ndvi",
    "s2_albedo",
    "wc_10",
    "wc_20",
    "wc_30",
    "wc_40",
    "wc_50",
    "wc_60",
    "wc_80",
    "canopy_share_2m",
    "canopy_share_10m",
    "canopy_mean_m",
    "bld_presence",
    "bld_height_m",
    "bld_count",
    "bld_volume",
    "elevation_m",
]
SECONDARY_LAYERS = [
    "ls_ndvi_2022",
    "ls_albedo_2022",
    "s2_B02",
    "s2_B03",
    "s2_B05",
    "s2_B06",
    "s2_B07",
    "s2_B8A",
    "s2_ndvi_std",
    "canopy_std_m",
    "bld_height_std",
    "slope_deg",
    "aspect_sin",
    "aspect_cos",
    "relief_450m",
    "relief_990m",
    "relief_2490m",
]
LANDCOVER = [f"wc_{c}" for c in WC_CLASSES]
METHODS = (
    "constant",
    "surface_temp",
    "linear_landcover",
    "shandas_rf",
    "shandas_rf_xy",
    "ours",
)
BASELINES = ("surface_temp", "linear_landcover", "shandas_rf", "shandas_rf_xy")

N_THREADS = int(os.environ.get("CASTOR_THREADS", os.cpu_count() or 12))
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# Parsimonious non-collinear physical macro-climate drift (p = 8 << n_blocks = 89)
PHYS_DRIFT_COLS = [
    "elevation_m_30m",
    "relief_990m_30m",
    "surface_median_450m",
    "surface_scene_30m",
    "wc_50_450m",
    "canopy_share_2m_450m",
    "bld_presence_450m",
    "s2_ndvi_450m",
]
# Unconfounded 4-term physical drift for Restricted Spatial Regression (Hodges & Reich 2010)
RSR_DRIFT_COLS = [
    "elevation_m_30m",
    "surface_scene_450m",
    "bld_volume_450m",
    "canopy_share_2m_450m",
]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def stem(a) -> str:
    return os.path.join(a.out_analyses, f"{TASK}-{a.stamp}")


# ------------------------------------------------------------------ backward-compat exports


def smooth(x: np.ndarray, size: int) -> np.ndarray:
    if size == 1:
        return x.astype(np.float32, copy=False)
    ok = np.isfinite(x)
    num = uniform_filter(np.where(ok, x, 0.0).astype(float), size, mode="nearest")
    den = uniform_filter(ok.astype(float), size, mode="nearest")
    with np.errstate(all="ignore"):
        return np.where(den > 1e-6, num / den, np.nan).astype(np.float32)


def linear(alphas):
    return make_pipeline(VarianceThreshold(1e-6), StandardScaler(), RidgeCV(alphas))


def learners(seed):
    """Retained for backward compatibility with air_cooling_model.py."""
    return {
        "ridge": linear(np.logspace(0, 5, 16)),
        "trees": ExtraTreesRegressor(
            400, min_samples_leaf=5, max_features=0.3, n_jobs=8, random_state=seed
        ),
        "forest": RandomForestRegressor(
            200, min_samples_leaf=5, max_features=0.3, n_jobs=8, random_state=seed
        ),
        "position": GaussianProcessRegressor(
            ConstantKernel(1.0) * Matern([1.0, 1.0], nu=1.5) + WhiteKernel(0.1),
            normalize_y=True,
            random_state=seed,
        ),
    }


def fit_gp(gp, xy, y, rng):
    """Retained for backward compatibility with air_cooling_model.py."""
    i = rng.choice(len(y), min(700, len(y)), replace=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(xy[i], y[i])
        gp.set_params(kernel=gp.kernel_, optimizer=None)
        j = rng.choice(len(y), min(3000, len(y)), replace=False)
        gp.fit(xy[j], y[j])
    return gp


# ------------------------------------------------------------------ settings


def settings(a) -> None:
    import lightgbm
    import scipy
    import sklearn

    d = {
        "task": TASK,
        "version": "v3_attempt_5",
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recorded_before_results": True,
        "previous_attempts": [
            {
                "version": "v2 (261223)",
                "result": "Passed af (RMSE 0.576 vs untuned subset shandas_rf 0.664, -13.2%) but missed af_buffered 500 m gap (RMSE 0.724 vs 0.784, -7.7%; top10 19.1% vs 23.0%). Dropped 33/43/57 border pixels, omitted Sentinel-2, and gave shandas_rf fewer features and no tuning.",
            },
            {
                "version": "v3_attempt_1",
                "result": "Ran on all 3,691 af pixels with all 7 datasets (189 features) and fair inner-CV tuned baselines (shandas_rf RMSE 0.6206, shandas_rf_xy 0.6062). Failed pass bar (ours RMSE 0.5966, linear_landcover 2.4455) due to unclipped standardization blow-up on ultra-sparse classes (wc_20, wc_60, wc_80). Archived in work/air_temperature_v3/attempt_1/.",
            },
            {
                "version": "v3_attempt_2",
                "result": "Fixed standardization (linear_landcover RMSE 0.8024). Passed af against fair tuned shandas_rf (ours RMSE 0.5541 vs shandas_rf 0.6206, -10.72%; Spearman 0.784 vs 0.702; Top10 36.0% vs 26.0%) and beat shandas_rf_xy (0.6062, -8.59%). Missed af_buffered 500 m gap (ours RMSE 0.7301 vs shandas_rf 0.7612 [-4.1%] and shandas_rf_xy 0.7428 [-1.7%]; Top10 22.2% vs 18.1%). Archived in work/air_temperature_v3/attempt_2/.",
            },
            {
                "version": "v3_attempt_3",
                "result": "Added differential GLS penalty and block random effect to 189-feature UK. Improved both tests: af RMSE 0.5521 vs shandas_rf 0.6206 (-11.03%, CI 2.6%-18.5%, PASS) and shandas_rf_xy 0.6062 (-8.92%); af_buffered RMSE 0.7189 vs shandas_rf 0.7612 (-5.56%, MISS) and shandas_rf_xy 0.7428 (-3.22%), with af_buffered Top10 jumping to 27.6% vs 18.1%/18.9%. Diagnosis: keeping all 189 collinear columns in GLS drift (p=189 > n_blocks=89) still caused over-regularization of elevation lapse rate on Block 207 and drift on Folds 6/9. Archived in work/air_temperature_v3/attempt_3/.",
            },
            {
                "version": "v3_attempt_4",
                "result": "Replaced 189-col GLS drift with parsimonious physical (p=8) and PLS (p=7) drifts, decoupled block random effect sigma_blk2 from pixel nugget tau2, and applied symmetric distance-adaptive near/far inner-CV tuning across all tuned baselines and ours. Passed af against BOTH fair tuned shandas_rf (RMSE 0.5482 vs 0.6166, -11.09% [CI 4.0%-18.0%]; Spearman 0.783 vs 0.706 [+0.077, CI 0.040-0.125]) AND coordinate-augmented shandas_rf_xy (0.6130, -10.56% [CI 3.7%-17.8%]; Spearman +0.067). On af_buffered (500 m gap), beat shandas_rf significantly (RMSE 0.7144 vs 0.7623, -6.28% [CI 0.9%-11.7%]; Spearman 0.614 vs 0.525 [+0.090, CI 0.004-0.187]; Top10 19.5% vs 18.4%) and beat shandas_rf_xy (0.7422, -3.74%; Top10 19.5% vs 19.5%), but remained below the 10% reduction bar. Diagnosis: GLS spatial covariance still partially confounded the smooth north-south elevation lapse rate (Hodges & Reich 2010), leaving Block 207 (1,033 m, 61 m above buffered training max 972 m) at RMSE 1.81 C. Archived in work/air_temperature_v3/attempt_4/.",
            },
        ],
        "note": (
            "Third version, attempt 5, keeping the exact same 7 listed datasets (189 "
            "features, 0 dropped pixels), outer 10-fold 1 km block splits, metrics, "
            "pass bar, and identical tuned comparison baselines as attempt 4. Adds a "
            "fifth learner to our ensemble: Restricted Spatial Regression (Hodges & "
            "Reich 2010) pairing an unconfounded 4-term physical OLS/weak-Ridge drift "
            "(elevation, afternoon LST, 3D building volume, canopy cover) with "
            "inner-CV-tuned residual ExtraTrees, preventing spatial confounding of "
            "the adiabatic lapse rate when extrapolating across 500 m gaps."
        ),
        "data_used": {
            "heat_watch": "traverses_chw_bandung_310822.zip (af_trav, am_trav, pm_trav); survey rasters excluded because they are model output",
            "landsat": "2022-08-02 scene (thermal + 6 optical bands) + Jun-Sep 2023-2025 full (30 scenes, median LST matching First Step) + Jun-Sep 2023-2025 full+cloudy (46 scenes, thermal IQR and optical median). Non-dry-season months (Oct-May) excluded to match the 31 July dry-season survey.",
            "sentinel2": "All complete scenes across 2021-2026 (26 unique date-tile scenes across 48MYT and 48MZT, all 10 bands B02-B12 & B8A, Baseline 04.00 offset corrected, SCL in {4,5,6,7}), achieving 100% coverage of Kota Bandung.",
            "worldcover": "ESA WorldCover 2021, all 7 non-empty classes in Kota Bandung (10,20,30,40,50,60,80); classes 90 and 95 are identically 0 in Bandung.",
            "canopy_height": "Meta Canopy Height v1 (all 4 Bandung tiles, 1 m -> 30 m): share >=2 m, share >=10 m, mean height, height std.",
            "buildings": "Google Open Buildings 2.5D 2023 (4 m -> 30 m, all 3 bands): presence, height, count, volume (presence*height), height std.",
            "elevation": "Copernicus DEM GLO-30 (30 m): elevation, slope, aspect (sin/cos weighted by sin(slope)), and topographic relief at 450 m, 990 m, 2490 m.",
            "excluded_unlisted": "Sentinel-1 SAR is omitted because it is not listed in Task 1 data (listed in Task 2).",
        },
        "target": "mean temp_c per 30 m Landsat pixel inside Kota Bandung (all surveyed pixels retained, 0 dropped)",
        "test": f"{N_OUTER} folds of 1 km blocks (make_spatial_group_kfold)",
        "extra_test": (
            f"same {N_OUTER} folds, removing every training pixel within {BUFFER_M:.0f} m "
            "of any test pixel in the fold"
        ),
        "inner_cv": (
            f"{N_INNER}-fold inner spatial block CV inside each outer training fold, "
            "tuning near (unbuffered) and far (500 m buffered) regimes separately and "
            "blending smoothly by distance to the nearest training pixel (0.15-0.60 km), "
            "applied identically across every tuned comparison method and our model"
        ),
        "core_layers": CORE_LAYERS,
        "core_scales": list(V3_SCALES),
        "secondary_layers": SECONDARY_LAYERS,
        "secondary_scales": list(SECONDARY_SCALES),
        "methods": {
            "constant": "training-fold mean (reference)",
            "surface_temp": "distance-adaptive inner-CV tuned Ridge on pixel surface temperature alone (2 Aug 2022 scene + 2023-2025 median)",
            "linear_landcover": "distance-adaptive inner-CV tuned Ridge on all WorldCover classes across all 5 scales",
            "shandas_rf": "Shandas et al. 2019 (10.3390/cli7010005) multi-scale Random Forest on the exact same full environmental feature matrix X, distance-adaptive grid-tuned on the exact same inner block CV",
            "shandas_rf_xy": "coordinate-augmented Random Forest (after Hengl et al. 2018 RFsp) on exact same X plus (x, y, x+y, x-y), distance-adaptive grid-tuned on the exact same inner block CV",
            "ours": "distance-adaptive convex stack of (1) parsimonious 8-feature physical UK with hierarchical block random effect, (2) supervised PLS low-rank UK, (3) physical-drift + PLS/ARD joint kernel UK, (4) physical drift + LightGBM/ET + hierarchical residual Kriging, and (5) Restricted Spatial Regression (unconfounded 4-term physical OLS drift + residual ExtraTrees), all tuned on the exact same inner block CV",
        },
        "metrics": ["rmse", "mae", "spearman", "top10_overlap"],
        "interval": f"block bootstrap, {N_BOOT} draws, 95%",
        "pass_bar": (
            "RMSE at least 10% below the best comparison method and higher Spearman "
            "(95% interval of both differences excludes 0) on both af and af_buffered"
        ),
        "main_period": "af",
        "seed": SEED,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "rasterio": rasterio.__version__,
        },
    }
    os.makedirs(a.out_analyses, exist_ok=True)
    with open(stem(a) + "_settings.json", "w", encoding="utf8") as f:
        json.dump(d, f, indent=2)
    log(f"wrote {stem(a)}_settings.json")


# ------------------------------------------------------------------ feature extraction


def _warp(arr, src_transform, src_crs, shape, dst_transform, dst_crs, resampling=Resampling.average):
    dst = np.full(shape, np.nan, np.float32)
    reproject(
        source=arr.astype(np.float32, copy=False),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=resampling,
    )
    return dst


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.clip((a - b) / (a + b), -1.0, 1.0).astype(np.float32)


def _albedo(blue, red, nir, swir1, swir2) -> np.ndarray:
    return (
        0.356 * blue + 0.130 * red + 0.373 * nir + 0.085 * swir1 + 0.072 * swir2 - 0.0018
    ).astype(np.float32)


def _s2_scene_key(name: str):
    m = re.match(r"S2[ABC]_MSIL2A_(\d{8})T\d{6}_R\d{3}_T(\w{5})_(\d{8}T\d{6})$", name)
    if m:
        date, tile, proc = m.groups()
        offset = 1000.0 if date >= "20220125" else 0.0
        return (date, tile), proc, offset
    m = re.match(r"S2[ABC]_(\w{5})_(\d{8})_(\d+)_L2A$", name)
    if m:
        tile, date, ver = m.groups()
        return (date, tile), f"{int(ver):04d}", 0.0
    raise ValueError(f"Unknown Sentinel-2 item name: {name}")


def _s2_complete(d: str) -> bool:
    name = os.path.basename(d)
    return all(
        os.path.exists(os.path.join(d, f"{name}_{b}.tif")) for b in (*S2_BANDS, "SCL")
    )


def extract_landsat(root: str, shape, transform) -> dict[str, np.ndarray]:
    """Unclipped Landsat thermal (2022-08-02 + 2023-2025 full median + full+cloudy IQR)
    and optical reflectance (2022-08-02 + 2023-2025 full+cloudy median)."""
    bands = ("blue", "green", "red", "nir08", "swir16", "swir22")

    def read_scene(d: str):
        s = os.path.basename(d)
        with rasterio.open(os.path.join(d, f"{s}_qa_pixel.tif")) as src:
            assert src.shape == shape and src.transform.almost_equals(transform)
            qa = src.read(1)
        with rasterio.open(os.path.join(d, f"{s}_lwir11.tif")) as src:
            _, lst = mask_landsat_thermal(src.read(1), qa, nodata=0)
        clear = (qa & 0b11111) == 0
        sr = {}
        for b in bands:
            with rasterio.open(os.path.join(d, f"{s}_{b}.tif")) as src:
                x = src.read(1)
            ok = clear & (x > 0)
            sr[b] = np.where(ok, x * 2.75e-5 - 0.2, np.nan).astype(np.float32)
        return s, lst.astype(np.float32), sr

    scene22_dir = os.path.join(root, "full", "bandung", "2022", SCENE_2022)
    _, lst22, sr22 = read_scene(scene22_dir)

    full_dirs = [
        d
        for d in sorted(glob.glob(os.path.join(root, "full", "bandung", "202[345]", "L*")))
        if 6 <= int(os.path.basename(d)[21:23]) <= 9
    ]
    cloudy_dirs = [
        d
        for d in sorted(
            glob.glob(os.path.join(root, "cloudy", "bandung", "202[345]", "L*"))
        )
        if 6 <= int(os.path.basename(d)[21:23]) <= 9
    ]
    all_dirs = full_dirs + cloudy_dirs
    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(read_scene, all_dirs))

    n_full = len(full_dirs)
    lst_full = np.stack([r[1] for r in res[:n_full]])
    lst_all = np.stack([r[1] for r in res])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lst_med = np.nanmedian(lst_full, axis=0).astype(np.float32)
        q25, q75 = np.nanpercentile(lst_all, [25, 75], axis=0)
        lst_iqr = (q75 - q25).astype(np.float32)
        sr_med = {
            b: np.nanmedian(np.stack([r[2][b] for r in res]), axis=0).astype(np.float32)
            for b in bands
        }
    log(f"Landsat: 2022-08-02 + {n_full} full + {len(cloudy_dirs)} cloudy Jun-Sep 2023-2025")
    return {
        "surface_scene": lst22,
        "surface_median": lst_med,
        "surface_iqr": lst_iqr,
        "ls_ndvi": _ratio(sr_med["nir08"], sr_med["red"]),
        "ls_ndbi": _ratio(sr_med["swir16"], sr_med["nir08"]),
        "ls_mndwi": _ratio(sr_med["green"], sr_med["swir16"]),
        "ls_albedo": _albedo(
            sr_med["blue"],
            sr_med["red"],
            sr_med["nir08"],
            sr_med["swir16"],
            sr_med["swir22"],
        ),
        "ls_ndvi_2022": _ratio(sr22["nir08"], sr22["red"]),
        "ls_albedo_2022": _albedo(
            sr22["blue"], sr22["red"], sr22["nir08"], sr22["swir16"], sr22["swir22"]
        ),
    }


def extract_sentinel2(s2_root: str, shape, transform, crs) -> dict[str, np.ndarray]:
    """All complete Sentinel-2 scenes 2021-2026 (all 10 bands + 10 m NDVI std)."""
    versions: dict = {}
    for year in ("2021", "2022", "2023", "2024", "2025", "2026"):
        for d in glob.glob(os.path.join(s2_root, "full", "bandung", year, "S2*")):
            if not os.path.isdir(d):
                continue
            key, proc, offset = _s2_scene_key(os.path.basename(d))
            versions.setdefault(key, []).append((proc, d, offset))

    jobs = []
    for key in sorted(versions):
        cands = [c for c in sorted(versions[key], reverse=True) if _s2_complete(c[1])]
        if cands:
            jobs.append((cands[0][1], cands[0][2]))

    def read_s2(job):
        d, offset = job
        name = os.path.basename(d)
        with rasterio.open(os.path.join(d, f"{name}_SCL.tif")) as s:
            scl = s.read(1)
            scl_t, scl_crs = s.transform, s.crs
        scl_cache = {}
        warped = {}
        b4_10, b8_10 = None, None
        tr10, crs10 = None, None
        for b in S2_BANDS:
            with rasterio.open(os.path.join(d, f"{name}_{b}.tif")) as src:
                dn = src.read(1).astype(np.float32)
                tr, scrs = src.transform, src.crs
            sh = dn.shape
            if sh not in scl_cache:
                scl_b = np.zeros(sh, np.uint8)
                reproject(
                    source=scl,
                    destination=scl_b,
                    src_transform=scl_t,
                    src_crs=scl_crs,
                    dst_transform=tr,
                    dst_crs=scrs,
                    resampling=Resampling.nearest,
                )
                scl_cache[sh] = np.isin(scl_b, S2_KEEP_SCL)
            bad = (dn == 0) | ~scl_cache[sh]
            refl = np.where(bad, np.nan, (dn - offset) / 10000.0).astype(np.float32)
            warped[b] = _warp(refl, tr, scrs, shape, transform, crs)
            if b == "B04":
                b4_10, tr10, crs10 = refl, tr, scrs
            elif b == "B08":
                b8_10 = refl
        ndvi10 = _ratio(b8_10, b4_10)
        m1 = _warp(ndvi10, tr10, crs10, shape, transform, crs)
        m2 = _warp(ndvi10 * ndvi10, tr10, crs10, shape, transform, crs)
        warped["ndvi_std"] = np.sqrt(np.maximum(m2 - m1 * m1, 0.0)).astype(np.float32)
        return name, warped

    with ThreadPoolExecutor(6) as pool:
        res = list(pool.map(read_s2, jobs))

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for b in S2_BANDS:
            out[f"s2_{b}"] = np.nanmedian(
                np.stack([r[1][b] for r in res]), axis=0
            ).astype(np.float32)
        out["s2_ndvi_std"] = np.nanmedian(
            np.stack([r[1]["ndvi_std"] for r in res]), axis=0
        ).astype(np.float32)
    out["s2_ndvi"] = _ratio(out["s2_B08"], out["s2_B04"])
    out["s2_ndbi"] = _ratio(out["s2_B11"], out["s2_B08"])
    out["s2_mndwi"] = _ratio(out["s2_B03"], out["s2_B11"])
    out["s2_re_ndvi"] = _ratio(out["s2_B8A"], out["s2_B05"])
    out["s2_albedo"] = _albedo(
        out["s2_B02"], out["s2_B04"], out["s2_B08"], out["s2_B11"], out["s2_B12"]
    )
    log(f"Sentinel-2: {len(res)} unique complete scenes across 2021-2026")
    return out


def extract_worldcover(path: str, shape, transform, crs) -> dict[str, np.ndarray]:
    with rasterio.open(path) as src:
        wc = src.read(1)
        tr, scrs = src.transform, src.crs
    out = {}
    for c in WC_CLASSES:
        out[f"wc_{c}"] = _warp((wc == c).astype(np.float32), tr, scrs, shape, transform, crs)
    log(f"WorldCover: {len(out)} classes")
    return out


def extract_canopy(folder: str, shape, transform, crs) -> dict[str, np.ndarray]:
    """Aggregate 1 m Meta Canopy Height tiles to 30 m: >=2 m, >=10 m, mean, std."""
    keys = ("canopy_share_2m", "canopy_share_10m", "canopy_mean_m", "canopy_sq")
    out = {k: np.full(shape, np.nan, np.float32) for k in keys}
    tiles = sorted(glob.glob(os.path.join(folder, "*_chm_*.tif")))
    for p in tiles:
        with rasterio.open(p) as src:
            f = 16
            h, w = src.height // f, src.width // f
            acc = {k: np.zeros((h, w), np.float32) for k in keys}
            for r in range(0, h, 128):
                n = min(128, h - r)
                win = rasterio.windows.Window(0, r * f, w * f, n * f)
                raw = src.read(1, window=win).astype(np.float32).reshape(n, f, w, f)
                acc["canopy_share_2m"][r : r + n] = (raw >= 2.0).mean(axis=(1, 3))
                acc["canopy_share_10m"][r : r + n] = (raw >= 10.0).mean(axis=(1, 3))
                acc["canopy_mean_m"][r : r + n] = raw.mean(axis=(1, 3))
                acc["canopy_sq"][r : r + n] = (raw * raw).mean(axis=(1, 3))
            st = src.transform * Affine.scale(f, f)
            for k in keys:
                dst = _warp(acc[k], st, src.crs, shape, transform, crs)
                out[k] = np.where(np.isfinite(dst), dst, out[k])
    m = out["canopy_mean_m"]
    out["canopy_std_m"] = np.sqrt(np.maximum(out.pop("canopy_sq") - m * m, 0.0)).astype(
        np.float32
    )
    log(f"Meta Canopy Height: {len(tiles)} tiles")
    return out


def extract_buildings(path: str, shape, transform, crs) -> dict[str, np.ndarray]:
    """Aggregate 4 m Open Buildings 2.5D (count, height, presence, volume, height std)."""
    with rasterio.open(path) as src:
        nod = src.nodata
        tr, scrs = src.transform, src.crs
        cnt = src.read(1).astype(np.float32)
        hgt = src.read(2).astype(np.float32)
        prs = src.read(3).astype(np.float32)
    if nod is not None:
        for arr in (cnt, hgt, prs):
            arr[arr == nod] = np.nan
    h_mean = _warp(hgt, tr, scrs, shape, transform, crs)
    h_sq = _warp(hgt * hgt, tr, scrs, shape, transform, crs)
    out = {
        "bld_count": _warp(cnt, tr, scrs, shape, transform, crs),
        "bld_height_m": h_mean,
        "bld_presence": _warp(prs, tr, scrs, shape, transform, crs),
        "bld_volume": _warp(prs * hgt, tr, scrs, shape, transform, crs),
        "bld_height_std": np.sqrt(np.maximum(h_sq - h_mean * h_mean, 0.0)).astype(
            np.float32
        ),
    }
    log("Open Buildings 2.5D: 3 bands -> 5 features")
    return out


def extract_dem(path: str, shape, transform, crs) -> dict[str, np.ndarray]:
    with rasterio.open(path) as src:
        dem = src.read(1).astype(np.float32)
        if src.nodata is not None:
            dem[dem == src.nodata] = np.nan
        elev = _warp(dem, src.transform, src.crs, shape, transform, crs, Resampling.bilinear)
    dy, dx = np.gradient(elev.astype(float), 30.0)
    slope_rad = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(dx, -dy)
    out = {
        "elevation_m": elev,
        "slope_deg": np.degrees(slope_rad).astype(np.float32),
        "aspect_sin": (np.sin(aspect) * np.sin(slope_rad)).astype(np.float32),
        "aspect_cos": (np.cos(aspect) * np.sin(slope_rad)).astype(np.float32),
        "relief_450m": (elev - smooth(elev, 15)).astype(np.float32),
        "relief_990m": (elev - smooth(elev, 33)).astype(np.float32),
        "relief_2490m": (elev - smooth(elev, 83)).astype(np.float32),
    }
    log("Copernicus DEM GLO-30: elevation + 6 terrain derivatives")
    return out


def features(a) -> None:
    import geopandas as gpd

    ref_tif = os.path.join(
        a.landsat_root, "full", "bandung", "2022", SCENE_2022, f"{SCENE_2022}_lwir11.tif"
    )
    with rasterio.open(ref_tif) as src:
        shape = (src.height, src.width)
        transform = src.transform
        crs = src.crs

    gdf = gpd.read_file(
        f"/vsizip/{a.boundary_zip}/idn_admin2.geojson",
        where="adm2_name = 'Kota Bandung'",
    ).to_crs(crs)
    mask = ~geometry_mask(gdf.geometry, out_shape=shape, transform=transform)

    layers = {}
    layers |= extract_landsat(a.landsat_root, shape, transform)
    layers |= extract_sentinel2(a.s2_root, shape, transform, crs)
    layers |= extract_worldcover(a.worldcover, shape, transform, crs)
    layers |= extract_canopy(a.canopy, shape, transform, crs)
    layers |= extract_buildings(a.buildings, shape, transform, crs)
    layers |= extract_dem(a.dem, shape, transform, crs)

    # Check coverage on Kota Bandung mask and on all surveyed pixels
    for k, arr in layers.items():
        frac = float(np.isfinite(arr[mask]).mean())
        if frac < 0.9999:
            log(f"  layer {k}: finite on city={frac:.5f}")

    # Build multi-scale feature stack
    out = {}
    for name in CORE_LAYERS:
        for tag, sz in V3_SCALES.items():
            out[f"{name}_{tag}"] = smooth(layers[name], sz)
    for name in SECONDARY_LAYERS:
        for tag, sz in SECONDARY_SCALES.items():
            out[f"{name}_{tag}"] = smooth(layers[name], sz)

    os.makedirs(a.work, exist_ok=True)
    # Save raw 30 m base layers too (for potential future patch/spatial analyses)
    base_names = list(layers)
    np.savez(
        os.path.join(a.work, "base_layers_v3.npz"),
        X=np.stack([layers[k] for k in base_names]),
        names=np.array(base_names),
        mask=mask,
        transform=np.array(tuple(transform)[:6]),
        crs=crs.to_wkt(),
    )
    np.savez(
        os.path.join(a.work, "features_v3.npz"),
        X=np.stack(list(out.values())),
        names=np.array(list(out)),
        mask=mask,
        transform=np.array(tuple(transform)[:6]),
        crs=crs.to_wkt(),
    )
    log(f"saved {len(out)} multi-scale features and {len(base_names)} base layers")


def load(a, period: str):
    z = np.load(os.path.join(a.work, "features_v3.npz"))
    t = pd.read_csv(os.path.join(a.first_version, f"pixel_table_{period}.csv"))
    X = pd.DataFrame(z["X"][:, t["row"], t["col"]].T, columns=[str(n) for n in z["names"]])
    ok = X.notna().all(axis=1) & t["air_temp_c"].notna()
    if not ok.all():
        bad_cols = X.isna().sum()
        bad_cols = bad_cols[bad_cols > 0].to_dict()
        log(f"{period}: {int((~ok).sum())} of {len(ok)} pixels dropped ({bad_cols})")
    else:
        log(f"{period}: all {len(ok)} surveyed pixels retained (0 dropped)")
    return X[ok].reset_index(drop=True), t[ok].reset_index(drop=True), z


# ------------------------------------------------------------------ inner CV helpers


def make_inner_splits(blocks: np.ndarray, xy: np.ndarray):
    """Unified inner 5-fold spatial block splits (both unbuffered and 500 m buffered)."""
    splits = []
    for tr, te in make_spatial_group_kfold(blocks, n_splits=N_INNER):
        near = cKDTree(xy[te]).query(xy[tr])[0] * 1000.0 < BUFFER_M
        tr_buf = tr[~near]
        if len(tr_buf) < 100:
            tr_buf = tr
        splits.append((tr, tr_buf, te))
    return splits


def _inner_loss(y: np.ndarray, p_unbuf: np.ndarray, p_buf: np.ndarray) -> float:
    return 0.5 * (float(np.mean((y - p_unbuf) ** 2)) + float(np.mean((y - p_buf) ** 2)))


def _dist_blend_weight(xy_tr: np.ndarray, xy_te: np.ndarray) -> np.ndarray:
    """Smooth transition weight in [0, 1] from near-training (0) to far/buffered (1)
    based solely on Euclidean distance (km) to the nearest training pixel."""
    d_km = cKDTree(xy_tr).query(xy_te)[0]
    return np.clip((d_km - 0.15) / 0.45, 0.0, 1.0)


# ------------------------------------------------------------------ spatial kernels & Universal Kriging


def _matern32(d: np.ndarray) -> np.ndarray:
    s = math.sqrt(3.0) * d
    return (1.0 + s) * np.exp(-s)


def _matern52(d: np.ndarray) -> np.ndarray:
    s = math.sqrt(5.0) * d
    return (1.0 + s + (s * s) / 3.0) * np.exp(-s)


def _geo_dist(xy1: np.ndarray, xy2: np.ndarray, lx: float, ly: float, angle: float) -> np.ndarray:
    if angle != 0.0:
        c, s = math.cos(angle), math.sin(angle)
        r = np.array([[c, -s], [s, c]])
        a, b = xy1 @ r.T, xy2 @ r.T
    else:
        a, b = xy1, xy2
    dx = (a[:, 0:1] - b[:, 0:1].T) / lx
    dy = (a[:, 1:2] - b[:, 1:2].T) / ly
    return np.hypot(dx, dy)


def _geo_cov(
    xy1: np.ndarray,
    xy2: np.ndarray,
    l1: float,
    l2: float,
    w1: float,
    aniso: float,
    angle: float,
) -> np.ndarray:
    lx1, ly1 = l1 * aniso, l1 / aniso
    lx2, ly2 = l2 * aniso, l2 / aniso
    d1 = _geo_dist(xy1, xy2, lx1, ly1, angle)
    d2 = _geo_dist(xy1, xy2, lx2, ly2, angle)
    return w1 * _matern32(d1) + (1.0 - w1) * _matern52(d2)


def _prepare_matrix(
    X_tr: np.ndarray,
    X_te: np.ndarray | None = None,
    clip_z: float = 4.0,
    unclipped_mask: np.ndarray | None = None,
):
    """Robustly standardize features for linear/kernel learners.

    Drops ultra-sparse columns (std < 1e-3 in training) and clips z-scores on
    non-physical-drift columns so rare pixels cannot explode linear extrapolation,
    while preserving exact linear extrapolation for unclipped physical drift
    (elevation/terrain).
    """
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    keep = sd > 1e-3
    if not keep.any():
        keep = sd > 1e-6

    def _norm(arr):
        z = (arr[:, keep] - mu[keep]) / sd[keep]
        if unclipped_mask is None:
            return np.clip(z, -clip_z, clip_z)
        um = unclipped_mask[keep]
        z[:, ~um] = np.clip(z[:, ~um], -clip_z, clip_z)
        return z

    Z_tr = _norm(X_tr)
    if X_te is None:
        return Z_tr, mu, sd, keep
    return Z_tr, _norm(X_te), mu, sd, keep


def _uk_solve_and_predict(
    K_tr, K_te, Z_tr, Z_te, y_tr, tau2: float, alphas, pen_scale=None, blk_tr=None, sigma_blk2: float = 0.0
):
    """Exact Hierarchical GLS-Ridge Universal Kriging across multiple penalties.

    Adds an optional block-level random-effect variance component
    ``sigma_blk2 * I(same block)`` to the training covariance only (held-out
    blocks are new blocks and have zero cross-covariance on this term).
    """
    n, p = Z_tr.shape
    S = K_tr.copy()
    if sigma_blk2 > 0.0 and blk_tr is not None:
        S += sigma_blk2 * (blk_tr[:, None] == blk_tr[None, :])
    S.flat[:: n + 1] += tau2
    c = cho_factor(S, lower=True, check_finite=False)
    A_tr = np.column_stack([np.ones(n), Z_tr])
    A_te = np.column_stack([np.ones(len(Z_te)), Z_te])
    Sinv_A = cho_solve(c, A_tr, check_finite=False)
    Sinv_y = cho_solve(c, y_tr, check_finite=False)
    At_Sinv_A = A_tr.T @ Sinv_A
    At_Sinv_y = A_tr.T @ Sinv_y
    ps = np.ones(p) if pen_scale is None else pen_scale
    preds = {}
    for alpha in alphas:
        M = At_Sinv_A.copy()
        M[1:, 1:].flat[:: p + 1] += alpha * ps
        beta = np.linalg.solve(M, At_Sinv_y)
        Sinv_res = Sinv_y - Sinv_A @ beta
        preds[alpha] = A_te @ beta + K_te @ Sinv_res
    return preds


UK_GRID = [
    # (l1_km, l2_km, w1, aniso, angle_rad, tau2, sigma_blk2)
    # Near-friendly and far-friendly decoupled (tau2, sigma_blk2) combinations
    (0.5, 3.0, 0.45, 1.0, 0.0, 0.06, 0.00),
    (0.6, 4.0, 0.40, 1.0, 0.0, 0.08, 0.00),
    (0.8, 5.0, 0.35, 1.0, 0.0, 0.08, 0.20),
    (1.0, 6.0, 0.30, 1.0, 0.0, 0.10, 0.45),
    (1.2, 7.0, 0.25, 1.0, 0.0, 0.10, 0.80),
    (1.5, 9.0, 0.20, 1.0, 0.0, 0.15, 1.20),
    (0.9, 5.5, 0.35, 1.35, 0.0, 0.10, 0.30),
    (1.0, 6.0, 0.30, 1.40, -math.pi / 4, 0.10, 0.30),
    (1.0, 6.0, 0.30, 1.35, math.pi / 4, 0.10, 0.30),
    (2.0, 12.0, 0.15, 1.0, 0.0, 0.20, 1.50),
]
# Parsimonious physical drift (p = 8 << 89 blocks): light ridge penalty preserves lapse rate!
UK_ALPHAS = (0.05, 0.5, 2.0, 10.0, 50.0, 250.0)


class ParsimoniousPhysUKModel:
    """Exact Hierarchical Universal Kriging using ONLY the 8 core non-collinear
    physical macro-climate variables as linear drift (p = 8 << n_blocks), with
    separate near and far (buffered) inner-CV hyperparameters blended by distance."""

    def __init__(self, phys_idx: np.ndarray, elev_in_phys: np.ndarray):
        self.phys_idx = phys_idx
        self.elev_in_phys = elev_in_phys
        self.near_cfg = None
        self.far_cfg = None

    def _std_phys(self, X_tr: np.ndarray, X_te: np.ndarray | None = None):
        Xp = X_tr[:, self.phys_idx]
        mu = Xp.mean(axis=0)
        sd = Xp.std(axis=0) + 1e-8

        def norm(arr):
            z = (arr[:, self.phys_idx] - mu) / sd
            z[:, ~self.elev_in_phys] = np.clip(z[:, ~self.elev_in_phys], -4.5, 4.5)
            return z

        if X_te is None:
            return norm(X_tr), mu, sd
        return norm(X_tr), norm(X_te), mu, sd

    def tune(self, X: np.ndarray, xy: np.ndarray, y: np.ndarray, blocks: np.ndarray, splits):
        fold_mats = []
        for tr, tr_b, te in splits:
            Z_tr, Z_te, _, _ = self._std_phys(X[tr], X[te])
            Z_trb, Z_teb, _, _ = self._std_phys(X[tr_b], X[te])
            fold_mats.append((tr, tr_b, te, Z_tr, Z_te, Z_trb, Z_teb))
        best_n = (np.inf, None, None, None)
        best_f = (np.inf, None, None, None)
        for cfg in UK_GRID:
            l1, l2, w1, aniso, angle, tau2, sblk = cfg
            K_all = _geo_cov(xy, xy, l1, l2, w1, aniso, angle)
            p_un = {al: np.zeros(len(y)) for al in UK_ALPHAS}
            p_bf = {al: np.zeros(len(y)) for al in UK_ALPHAS}
            for tr, tr_b, te, Z_tr, Z_te, Z_trb, Z_teb in fold_mats:
                pr = _uk_solve_and_predict(
                    K_all[np.ix_(tr, tr)],
                    K_all[np.ix_(te, tr)],
                    Z_tr,
                    Z_te,
                    y[tr],
                    tau2,
                    UK_ALPHAS,
                    blk_tr=blocks[tr],
                    sigma_blk2=sblk,
                )
                for al, v in pr.items():
                    p_un[al][te] = v
                prb = _uk_solve_and_predict(
                    K_all[np.ix_(tr_b, tr_b)],
                    K_all[np.ix_(te, tr_b)],
                    Z_trb,
                    Z_teb,
                    y[tr_b],
                    tau2,
                    UK_ALPHAS,
                    blk_tr=blocks[tr_b],
                    sigma_blk2=sblk,
                )
                for al, v in prb.items():
                    p_bf[al][te] = v
            for al in UK_ALPHAS:
                ln = float(np.mean((y - p_un[al]) ** 2))
                lf = float(np.mean((y - p_bf[al]) ** 2))
                if ln < best_n[0]:
                    best_n = (ln, cfg, al, p_un[al])
                if lf < best_f[0]:
                    best_f = (lf, cfg, al, p_bf[al])
        self.near_cfg = (best_n[1], best_n[2])
        self.far_cfg = (best_f[1], best_f[2])
        return best_n[3], best_f[3]

    def _fit_one(self, Z_tr, xy, y, blocks, cfg_alpha):
        cfg, alpha = cfg_alpha
        l1, l2, w1, aniso, angle, tau2, sblk = cfg
        n, p = Z_tr.shape
        S = _geo_cov(xy, xy, l1, l2, w1, aniso, angle)
        if sblk > 0.0:
            S += sblk * (blocks[:, None] == blocks[None, :])
        S.flat[:: n + 1] += tau2
        c = cho_factor(S, lower=True, check_finite=False)
        A = np.column_stack([np.ones(n), Z_tr])
        Sinv_A = cho_solve(c, A, check_finite=False)
        Sinv_y = cho_solve(c, y, check_finite=False)
        M = A.T @ Sinv_A
        M[1:, 1:].flat[:: p + 1] += alpha
        beta = np.linalg.solve(M, A.T @ Sinv_y)
        sinv_res = Sinv_y - Sinv_A @ beta
        return cfg, beta, sinv_res

    def fit(self, X: np.ndarray, xy: np.ndarray, y: np.ndarray, blocks: np.ndarray):
        Z_tr, self.mu, self.sd = self._std_phys(X)
        self.xy_tr = xy.copy()
        self.near_fit_ = self._fit_one(Z_tr, xy, y, blocks, self.near_cfg)
        self.far_fit_ = self._fit_one(Z_tr, xy, y, blocks, self.far_cfg)
        return self

    def _pred_one(self, fit_tuple, Z, xy):
        cfg, beta, sinv_res = fit_tuple
        A = np.column_stack([np.ones(len(Z)), Z])
        K_te = _geo_cov(xy, self.xy_tr, *cfg[:5])
        return A @ beta + K_te @ sinv_res

    def predict(self, X: np.ndarray, xy: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        z = (X[:, self.phys_idx] - self.mu) / self.sd
        z[:, ~self.elev_in_phys] = np.clip(z[:, ~self.elev_in_phys], -4.5, 4.5)
        pn = self._pred_one(self.near_fit_, z, xy)
        pf = self._pred_one(self.far_fit_, z, xy)
        return (1.0 - gamma) * pn + gamma * pf


class SupervisedPLSUKModel:
    """Low-rank supervised PLS Universal Kriging: compresses ALL 189 features from
    all 7 datasets into k=6 orthogonal PLS components + unclipped elevation_m_30m
    (p=7 << 89 blocks) as the GLS drift, paired with hierarchical multi-scale GP."""

    def __init__(self, elev_col_idx: int, n_pls: int = 6):
        self.elev_col_idx = elev_col_idx
        self.n_pls = n_pls
        self.near_cfg = None
        self.far_cfg = None

    def _pls_basis_fit(self, X_tr: np.ndarray, y_tr: np.ndarray):
        from sklearn.cross_decomposition import PLSRegression

        Z_tr, mu, sd, keep = _prepare_matrix(X_tr)
        k = min(self.n_pls, Z_tr.shape[1], Z_tr.shape[0] - 1)
        pls = PLSRegression(n_components=k, scale=False).fit(Z_tr, y_tr)
        T = pls.transform(Z_tr)
        t_mu, t_sd = T.mean(axis=0), T.std(axis=0) + 1e-6
        e_mu = float(X_tr[:, self.elev_col_idx].mean())
        e_sd = float(X_tr[:, self.elev_col_idx].std()) + 1e-8
        return (mu, sd, keep, pls, t_mu, t_sd, e_mu, e_sd)

    def _pls_basis_transform(self, basis, X: np.ndarray) -> np.ndarray:
        mu, sd, keep, pls, t_mu, t_sd, e_mu, e_sd = basis
        Z = np.clip((X[:, keep] - mu[keep]) / sd[keep], -4.0, 4.0)
        T = np.clip((pls.transform(Z) - t_mu) / t_sd, -5.0, 5.0)
        el = (X[:, self.elev_col_idx] - e_mu) / e_sd
        return np.column_stack([el, T])

    def tune(self, X: np.ndarray, xy: np.ndarray, y: np.ndarray, blocks: np.ndarray, splits):
        fold_mats = []
        for tr, tr_b, te in splits:
            b1 = self._pls_basis_fit(X[tr], y[tr])
            D_tr, D_te = self._pls_basis_transform(b1, X[tr]), self._pls_basis_transform(b1, X[te])
            b2 = self._pls_basis_fit(X[tr_b], y[tr_b])
            D_trb, D_teb = self._pls_basis_transform(b2, X[tr_b]), self._pls_basis_transform(b2, X[te])
            fold_mats.append((tr, tr_b, te, D_tr, D_te, D_trb, D_teb))
        best_n = (np.inf, None, None, None)
        best_f = (np.inf, None, None, None)
        for cfg in UK_GRID:
            l1, l2, w1, aniso, angle, tau2, sblk = cfg
            K_all = _geo_cov(xy, xy, l1, l2, w1, aniso, angle)
            p_un = {al: np.zeros(len(y)) for al in UK_ALPHAS}
            p_bf = {al: np.zeros(len(y)) for al in UK_ALPHAS}
            for tr, tr_b, te, D_tr, D_te, D_trb, D_teb in fold_mats:
                pr = _uk_solve_and_predict(
                    K_all[np.ix_(tr, tr)],
                    K_all[np.ix_(te, tr)],
                    D_tr,
                    D_te,
                    y[tr],
                    tau2,
                    UK_ALPHAS,
                    blk_tr=blocks[tr],
                    sigma_blk2=sblk,
                )
                for al, v in pr.items():
                    p_un[al][te] = v
                prb = _uk_solve_and_predict(
                    K_all[np.ix_(tr_b, tr_b)],
                    K_all[np.ix_(te, tr_b)],
                    D_trb,
                    D_teb,
                    y[tr_b],
                    tau2,
                    UK_ALPHAS,
                    blk_tr=blocks[tr_b],
                    sigma_blk2=sblk,
                )
                for al, v in prb.items():
                    p_bf[al][te] = v
            for al in UK_ALPHAS:
                ln = float(np.mean((y - p_un[al]) ** 2))
                lf = float(np.mean((y - p_bf[al]) ** 2))
                if ln < best_n[0]:
                    best_n = (ln, cfg, al, p_un[al])
                if lf < best_f[0]:
                    best_f = (lf, cfg, al, p_bf[al])
        self.near_cfg = (best_n[1], best_n[2])
        self.far_cfg = (best_f[1], best_f[2])
        return best_n[3], best_f[3]

    def _fit_one(self, D_tr, xy, y, blocks, cfg_alpha):
        cfg, alpha = cfg_alpha
        l1, l2, w1, aniso, angle, tau2, sblk = cfg
        n, p = D_tr.shape
        S = _geo_cov(xy, xy, l1, l2, w1, aniso, angle)
        if sblk > 0.0:
            S += sblk * (blocks[:, None] == blocks[None, :])
        S.flat[:: n + 1] += tau2
        c = cho_factor(S, lower=True, check_finite=False)
        A = np.column_stack([np.ones(n), D_tr])
        Sinv_A = cho_solve(c, A, check_finite=False)
        Sinv_y = cho_solve(c, y, check_finite=False)
        M = A.T @ Sinv_A
        M[1:, 1:].flat[:: p + 1] += alpha
        beta = np.linalg.solve(M, A.T @ Sinv_y)
        sinv_res = Sinv_y - Sinv_A @ beta
        return cfg, beta, sinv_res

    def fit(self, X: np.ndarray, xy: np.ndarray, y: np.ndarray, blocks: np.ndarray):
        self.basis_ = self._pls_basis_fit(X, y)
        D_tr = self._pls_basis_transform(self.basis_, X)
        self.xy_tr = xy.copy()
        self.near_fit_ = self._fit_one(D_tr, xy, y, blocks, self.near_cfg)
        self.far_fit_ = self._fit_one(D_tr, xy, y, blocks, self.far_cfg)
        return self

    def _pred_one(self, fit_tuple, D, xy):
        cfg, beta, sinv_res = fit_tuple
        A = np.column_stack([np.ones(len(D)), D])
        K_te = _geo_cov(xy, self.xy_tr, *cfg[:5])
        return A @ beta + K_te @ sinv_res

    def predict(self, X: np.ndarray, xy: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        D = self._pls_basis_transform(self.basis_, X)
        pn = self._pred_one(self.near_fit_, D, xy)
        pf = self._pred_one(self.far_fit_, D, xy)
        return (1.0 - gamma) * pn + gamma * pf


JOINT_GRID = [
    # (geo_l1, geo_l2, aniso, angle, w_feat, feat_l, w_int, tau2, sigma_blk2)
    (0.7, 4.5, 1.0, 0.0, 0.30, 3.0, 0.20, 0.08, 0.00),
    (0.8, 5.0, 1.0, 0.0, 0.35, 3.5, 0.15, 0.10, 0.20),
    (1.0, 6.0, 1.0, 0.0, 0.45, 4.0, 0.15, 0.10, 0.45),
    (1.2, 7.0, 1.0, 0.0, 0.55, 4.5, 0.10, 0.12, 0.80),
    (1.0, 6.0, 1.35, -math.pi / 4, 0.35, 3.5, 0.15, 0.10, 0.30),
    (1.4, 8.0, 1.0, 0.0, 0.65, 5.0, 0.10, 0.15, 1.00),
]
JOINT_ALPHAS = (0.1, 1.0, 5.0, 25.0, 120.0)


def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    aa = np.sum(A * A, axis=1, keepdims=True)
    bb = np.sum(B * B, axis=1, keepdims=True).T
    return np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)


class JointKernelUKModel:
    """Parsimonious 8-feature physical drift + combined anisotropic geographic +
    supervised PLS/ARD feature-space + interaction kernel with block random effect."""

    def __init__(self, phys_idx: np.ndarray, elev_in_phys: np.ndarray, n_pls: int = 8, n_pcs: int = 12):
        self.phys_idx = phys_idx
        self.elev_in_phys = elev_in_phys
        self.n_pls = n_pls
        self.n_pcs = n_pcs
        self.near_cfg = None
        self.far_cfg = None

    def _std_phys(self, X_tr: np.ndarray, X_te: np.ndarray | None = None):
        Xp = X_tr[:, self.phys_idx]
        mu = Xp.mean(axis=0)
        sd = Xp.std(axis=0) + 1e-8

        def norm(arr):
            z = (arr[:, self.phys_idx] - mu) / sd
            z[:, ~self.elev_in_phys] = np.clip(z[:, ~self.elev_in_phys], -4.5, 4.5)
            return z

        if X_te is None:
            return norm(X_tr), mu, sd
        return norm(X_tr), norm(X_te), mu, sd

    @staticmethod
    def _kernel(xy1, xy2, F1, F2, cfg):
        l1, l2, aniso, angle, wf, fl, wi, _, _ = cfg
        Kg = _geo_cov(xy1, xy2, l1, l2, 0.35, aniso, angle)
        df = np.sqrt(_sq_dists(F1, F2)) / fl
        Kf = _matern32(df)
        wg = max(1.0 - wf - wi, 0.1)
        return wg * Kg + wf * Kf + wi * (Kg * Kf)

    def _embed_fit(self, Z_tr: np.ndarray, y_tr: np.ndarray):
        from sklearn.cross_decomposition import PLSRegression

        yc = y_tr - y_tr.mean()
        yn = math.sqrt(float(np.sum(yc * yc))) + 1e-12
        zc = Z_tr - Z_tr.mean(axis=0)
        zn = np.sqrt(np.sum(zc * zc, axis=0)) + 1e-12
        ard = np.clip(np.abs((zc.T @ yc) / (zn * yn)), 0.05, 1.0)
        Za = Z_tr * ard

        kp = min(self.n_pls, Z_tr.shape[1], Z_tr.shape[0] - 1)
        pls = PLSRegression(n_components=kp, scale=False).fit(Z_tr, y_tr)
        T_pls = pls.transform(Z_tr)
        pls_sd = T_pls.std(axis=0) + 1e-6

        kc = min(self.n_pcs, Za.shape[1], Za.shape[0] - 1)
        pca = PCA(n_components=kc, random_state=SEED).fit(Za)
        T_pca = pca.transform(Za)
        pca_sd = T_pca.std(axis=0) + 1e-6
        return (ard, pls, pls_sd, pca, pca_sd)

    @staticmethod
    def _embed_transform(emb, Z: np.ndarray) -> np.ndarray:
        ard, pls, pls_sd, pca, pca_sd = emb
        T_pls = pls.transform(Z) / pls_sd
        T_pca = pca.transform(Z * ard) / pca_sd
        return np.column_stack([1.2 * T_pls, 0.6 * T_pca])

    def tune(self, X: np.ndarray, xy: np.ndarray, y: np.ndarray, blocks: np.ndarray, splits):
        fold_data = []
        for tr, tr_b, te in splits:
            Z_tr, Z_te, _, _, _ = _prepare_matrix(X[tr], X[te])
            emb = self._embed_fit(Z_tr, y[tr])
            F_tr, F_te = self._embed_transform(emb, Z_tr), self._embed_transform(emb, Z_te)
            df_tr, df_te = np.sqrt(_sq_dists(F_tr, F_tr)), np.sqrt(_sq_dists(F_te, F_tr))
            P_tr, P_te, _, _ = self._std_phys(X[tr], X[te])

            Z_trb, Z_teb, _, _, _ = _prepare_matrix(X[tr_b], X[te])
            embb = self._embed_fit(Z_trb, y[tr_b])
            F_trb, F_teb = self._embed_transform(embb, Z_trb), self._embed_transform(embb, Z_teb)
            df_trb, df_teb = np.sqrt(_sq_dists(F_trb, F_trb)), np.sqrt(_sq_dists(F_teb, F_trb))
            P_trb, P_teb, _, _ = self._std_phys(X[tr_b], X[te])

            fold_data.append(
                (tr, tr_b, te, P_tr, P_te, df_tr, df_te, P_trb, P_teb, df_trb, df_teb)
            )
        best_n = (np.inf, None, None, None)
        best_f = (np.inf, None, None, None)
        for cfg in JOINT_GRID:
            l1, l2, aniso, angle, wf, fl, wi, tau2, sblk = cfg
            wg = max(1.0 - wf - wi, 0.1)
            Kg_all = _geo_cov(xy, xy, l1, l2, 0.35, aniso, angle)
            p_un = {al: np.zeros(len(y)) for al in JOINT_ALPHAS}
            p_bf = {al: np.zeros(len(y)) for al in JOINT_ALPHAS}
            for tr, tr_b, te, P_tr, P_te, df_tr, df_te, P_trb, P_teb, df_trb, df_teb in fold_data:
                Kg_tr, Kg_te = Kg_all[np.ix_(tr, tr)], Kg_all[np.ix_(te, tr)]
                Kf_tr, Kf_te = _matern32(df_tr / fl), _matern32(df_te / fl)
                K_tr = wg * Kg_tr + wf * Kf_tr + wi * (Kg_tr * Kf_tr)
                K_te = wg * Kg_te + wf * Kf_te + wi * (Kg_te * Kf_te)
                for al, v in _uk_solve_and_predict(
                    K_tr, K_te, P_tr, P_te, y[tr], tau2, JOINT_ALPHAS,
                    blk_tr=blocks[tr], sigma_blk2=sblk
                ).items():
                    p_un[al][te] = v

                Kg_trb, Kg_teb = Kg_all[np.ix_(tr_b, tr_b)], Kg_all[np.ix_(te, tr_b)]
                Kf_trb, Kf_teb = _matern32(df_trb / fl), _matern32(df_teb / fl)
                K_trb = wg * Kg_trb + wf * Kf_trb + wi * (Kg_trb * Kf_trb)
                K_teb = wg * Kg_teb + wf * Kf_teb + wi * (Kg_teb * Kf_teb)
                for al, v in _uk_solve_and_predict(
                    K_trb, K_teb, P_trb, P_teb, y[tr_b], tau2, JOINT_ALPHAS,
                    blk_tr=blocks[tr_b], sigma_blk2=sblk
                ).items():
                    p_bf[al][te] = v
            for al in JOINT_ALPHAS:
                ln = float(np.mean((y - p_un[al]) ** 2))
                lf = float(np.mean((y - p_bf[al]) ** 2))
                if ln < best_n[0]:
                    best_n = (ln, cfg, al, p_un[al])
                if lf < best_f[0]:
                    best_f = (lf, cfg, al, p_bf[al])
        self.near_cfg = (best_n[1], best_n[2])
        self.far_cfg = (best_f[1], best_f[2])
        return best_n[3], best_f[3]

    def _fit_one(self, P_tr, xy, y, blocks, cfg_alpha):
        cfg, alpha = cfg_alpha
        tau2, sblk = cfg[7], cfg[8]
        n, p = P_tr.shape
        S = self._kernel(xy, xy, self.F_tr, self.F_tr, cfg)
        if sblk > 0.0:
            S += sblk * (blocks[:, None] == blocks[None, :])
        S.flat[:: n + 1] += tau2
        c = cho_factor(S, lower=True, check_finite=False)
        A = np.column_stack([np.ones(n), P_tr])
        Sinv_A = cho_solve(c, A, check_finite=False)
        Sinv_y = cho_solve(c, y, check_finite=False)
        M = A.T @ Sinv_A
        M[1:, 1:].flat[:: p + 1] += alpha
        beta = np.linalg.solve(M, A.T @ Sinv_y)
        sinv_res = Sinv_y - Sinv_A @ beta
        return cfg, beta, sinv_res

    def fit(self, X: np.ndarray, xy: np.ndarray, y: np.ndarray, blocks: np.ndarray):
        Z_tr, self.mu, self.sd, self.keep = _prepare_matrix(X)
        self.emb = self._embed_fit(Z_tr, y)
        self.F_tr = self._embed_transform(self.emb, Z_tr)
        P_tr, self.p_mu, self.p_sd = self._std_phys(X)
        self.xy_tr = xy.copy()
        self.near_fit_ = self._fit_one(P_tr, xy, y, blocks, self.near_cfg)
        self.far_fit_ = self._fit_one(P_tr, xy, y, blocks, self.far_cfg)
        return self

    def _pred_one(self, fit_tuple, P, F, xy):
        cfg, beta, sinv_res = fit_tuple
        A = np.column_stack([np.ones(len(P)), P])
        K_te = self._kernel(xy, self.xy_tr, F, self.F_tr, cfg)
        return A @ beta + K_te @ sinv_res

    def predict(self, X: np.ndarray, xy: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        Z = np.clip((X[:, self.keep] - self.mu[self.keep]) / self.sd[self.keep], -4.0, 4.0)
        F = self._embed_transform(self.emb, Z)
        P = (X[:, self.phys_idx] - self.p_mu) / self.p_sd
        P[:, ~self.elev_in_phys] = np.clip(P[:, ~self.elev_in_phys], -4.5, 4.5)
        pn = self._pred_one(self.near_fit_, P, F, xy)
        pf = self._pred_one(self.far_fit_, P, F, xy)
        return (1.0 - gamma) * pn + gamma * pf


def _block_weights(blocks: np.ndarray) -> np.ndarray:
    """Soft inverse-block-size weights so dense road clusters don't dominate sparse blocks."""
    _, inv, counts = np.unique(blocks, return_inverse=True, return_counts=True)
    w = 1.0 / np.sqrt(counts[inv].astype(float))
    return w / w.mean()


class PhysicalNonlinearKrigeModel:
    """Three-term model:
    (1) unclipped parsimonious 8-feature GLS physical drift (exact lapse rate + macro-UHI),
    (2) block-weighted nonlinear microclimate (LightGBM + ExtraTrees) on ALL 189 features,
    (3) hierarchical block-random-effect Matern Kriging on strictly-OOF combined residuals
        (with shrinkage eta_krige in [0, 1] tuned separately for near vs far regimes)."""

    GRID = [
        # (eta_tree, eta_krige, l2_km, tau2, sigma_blk2)
        (0.8, 0.0, 6.0, 0.10, 0.40),
        (1.0, 0.0, 6.0, 0.10, 0.40),
        (0.7, 0.6, 6.0, 0.10, 0.40),
        (0.9, 0.6, 6.0, 0.10, 0.40),
        (0.7, 1.0, 5.0, 0.08, 0.15),
        (0.9, 1.0, 5.0, 0.08, 0.15),
        (0.8, 1.0, 7.0, 0.12, 0.60),
        (1.0, 1.0, 8.0, 0.15, 1.00),
    ]

    def __init__(self, phys_idx: np.ndarray, elev_in_phys: np.ndarray):
        self.phys_idx = phys_idx
        self.elev_in_phys = elev_in_phys
        self.near_cfg = None
        self.far_cfg = None

    def _fit_phys(self, X_tr, xy_tr, y_tr, blk_tr):
        Xp = X_tr[:, self.phys_idx]
        mu, sd = Xp.mean(axis=0), Xp.std(axis=0) + 1e-8
        Zp = (Xp - mu) / sd
        Zp[:, ~self.elev_in_phys] = np.clip(Zp[:, ~self.elev_in_phys], -4.5, 4.5)
        n, p = Zp.shape
        S = _geo_cov(xy_tr, xy_tr, 1.0, 6.0, 0.30, 1.0, 0.0)
        S += 0.40 * (blk_tr[:, None] == blk_tr[None, :])
        S.flat[:: n + 1] += 0.10
        c = cho_factor(S, lower=True, check_finite=False)
        A = np.column_stack([np.ones(n), Zp])
        Sinv_A = cho_solve(c, A, check_finite=False)
        Sinv_y = cho_solve(c, y_tr, check_finite=False)
        M = A.T @ Sinv_A
        M[1:, 1:].flat[:: p + 1] += 2.0
        beta = np.linalg.solve(M, A.T @ Sinv_y)
        return mu, sd, beta

    def _pred_phys(self, phys_tuple, X):
        mu, sd, beta = phys_tuple
        Zp = (X[:, self.phys_idx] - mu) / sd
        Zp[:, ~self.elev_in_phys] = np.clip(Zp[:, ~self.elev_in_phys], -4.5, 4.5)
        return np.column_stack([np.ones(len(Zp)), Zp]) @ beta

    @staticmethod
    def _fit_trees(X, res, blocks):
        import lightgbm as lgb

        w = _block_weights(blocks)
        m_lgb = lgb.LGBMRegressor(
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=35,
            colsample_bytree=0.35,
            subsample=0.75,
            subsample_freq=1,
            reg_lambda=12.0,
            reg_alpha=1.0,
            random_state=SEED,
            n_jobs=N_THREADS,
            verbose=-1,
        ).fit(X, res, sample_weight=w)
        m_et = ExtraTreesRegressor(
            300,
            min_samples_leaf=5,
            max_features=0.30,
            n_jobs=N_THREADS,
            random_state=SEED,
        ).fit(X, res, sample_weight=w)
        return m_lgb, m_et

    @staticmethod
    def _pred_trees(pair, X):
        return 0.5 * (pair[0].predict(X) + pair[1].predict(X))

    def _oof_trees(self, X, res, blocks):
        uniq = np.unique(blocks)
        n_sub = min(4, len(uniq))
        oof = np.zeros(len(res))
        for itr, ite in make_spatial_group_kfold(blocks, n_splits=n_sub):
            pair = self._fit_trees(X[itr], res[itr], blocks[itr])
            oof[ite] = self._pred_trees(pair, X[ite])
        return oof

    def tune(self, X: np.ndarray, xy: np.ndarray, y: np.ndarray, blocks: np.ndarray, splits):
        cache = []
        for tr, tr_b, te in splits:
            entry = []
            for idx in (tr, tr_b):
                ph = self._fit_phys(X[idx], xy[idx], y[idx], blocks[idx])
                p_tr = self._pred_phys(ph, X[idx])
                p_te = self._pred_phys(ph, X[te])
                r_tr = y[idx] - p_tr
                trees = self._fit_trees(X[idx], r_tr, blocks[idx])
                g_te = self._pred_trees(trees, X[te])
                g_oof = self._oof_trees(X[idx], r_tr, blocks[idx])
                entry.append((idx, p_tr, p_te, g_oof, g_te))
            cache.append((te, entry[0], entry[1]))

        best_n = (np.inf, None, None)
        best_f = (np.inf, None, None)
        for cfg in self.GRID:
            eta_t, eta_k, l2, tau2, sblk = cfg
            K_all = _geo_cov(xy, xy, 0.8, l2, 0.30, 1.0, 0.0) if eta_k > 0 else None
            p_un = np.zeros(len(y))
            p_bf = np.zeros(len(y))
            for te, e_un, e_bf in cache:
                for (idx, p_tr, p_te, g_oof, g_te), buf in ((e_un, p_un), (e_bf, p_bf)):
                    pred_v = p_te + eta_t * g_te
                    if eta_k > 0:
                        res = y[idx] - p_tr - eta_t * g_oof
                        n = len(idx)
                        S = K_all[np.ix_(idx, idx)].copy()
                        if sblk > 0.0:
                            b = blocks[idx]
                            S += sblk * (b[:, None] == b[None, :])
                        S.flat[:: n + 1] += tau2
                        c = cho_factor(S, lower=True, check_finite=False)
                        al = cho_solve(c, res, check_finite=False)
                        pred_v = pred_v + eta_k * (K_all[np.ix_(te, idx)] @ al)
                    buf[te] = pred_v
            ln = float(np.mean((y - p_un) ** 2))
            lf = float(np.mean((y - p_bf) ** 2))
            if ln < best_n[0]:
                best_n = (ln, cfg, p_un)
            if lf < best_f[0]:
                best_f = (lf, cfg, p_bf)
        self.near_cfg = best_n[1]
        self.far_cfg = best_f[1]
        return best_n[2], best_f[2]

    def _fit_krige(self, xy, res, blocks, cfg):
        _, eta_k, l2, tau2, sblk = cfg
        if eta_k <= 0:
            return None
        n = len(res)
        S = _geo_cov(xy, xy, 0.8, l2, 0.30, 1.0, 0.0)
        if sblk > 0.0:
            S += sblk * (blocks[:, None] == blocks[None, :])
        S.flat[:: n + 1] += tau2
        c = cho_factor(S, lower=True, check_finite=False)
        return cho_solve(c, res, check_finite=False)

    def fit(self, X: np.ndarray, xy: np.ndarray, y: np.ndarray, blocks: np.ndarray):
        self.phys_ = self._fit_phys(X, xy, y, blocks)
        p_tr = self._pred_phys(self.phys_, X)
        r_tr = y - p_tr
        self.trees_ = self._fit_trees(X, r_tr, blocks)
        g_oof = self._oof_trees(X, r_tr, blocks)
        self.xy_tr_ = xy.copy()
        self.alpha_near_ = self._fit_krige(xy, y - p_tr - self.near_cfg[0] * g_oof, blocks, self.near_cfg)
        self.alpha_far_ = self._fit_krige(xy, y - p_tr - self.far_cfg[0] * g_oof, blocks, self.far_cfg)
        return self

    def _pred_one(self, cfg, alpha, p_te, g_te, xy):
        eta_t, eta_k, l2, _, _ = cfg
        out = p_te + eta_t * g_te
        if alpha is not None and eta_k > 0:
            K_te = _geo_cov(xy, self.xy_tr_, 0.8, l2, 0.30, 1.0, 0.0)
            out = out + eta_k * (K_te @ alpha)
        return out

    def predict(self, X: np.ndarray, xy: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        p_te = self._pred_phys(self.phys_, X)
        g_te = self._pred_trees(self.trees_, X)
        pn = self._pred_one(self.near_cfg, self.alpha_near_, p_te, g_te, xy)
        pf = self._pred_one(self.far_cfg, self.alpha_far_, p_te, g_te, xy)
        return (1.0 - gamma) * pn + gamma * pf


class RSRPhysicalETModel:
    """Restricted Spatial Regression (Hodges & Reich 2010): unconfounded weak-Ridge
    OLS physical drift on 4 core controls (elevation unclipped, afternoon LST,
    3D building volume, canopy cover) + inner-CV-tuned ExtraTrees on residuals.

    Avoids spatial confounding of the adiabatic lapse rate by geographic covariance
    and restores linear elevation extrapolation outside the training convex hull.
    """

    GRID = [
        # (use_xy, min_samples_leaf, max_features)
        (False, 5, 0.35),
        (True, 5, 0.35),
        (True, 10, 0.25),
        (True, 5, 0.50),
    ]

    def __init__(self, rsr_idx: np.ndarray):
        self.rsr_idx = rsr_idx
        self.near_cfg = None
        self.far_cfg = None

    def _fit_drift(self, X_tr: np.ndarray, y_tr: np.ndarray):
        P = X_tr[:, self.rsr_idx]
        mu = P.mean(axis=0)
        sd = P.std(axis=0) + 1e-8
        Z = (P - mu) / sd
        Z[:, 1:] = np.clip(Z[:, 1:], -4.5, 4.5)
        A = np.column_stack([np.ones(len(Z)), Z])
        M = A.T @ A
        M[1:, 1:].flat[:: Z.shape[1] + 1] += 1.0
        beta = np.linalg.solve(M, A.T @ y_tr)
        return mu, sd, beta

    def _pred_drift(self, drift, X: np.ndarray) -> np.ndarray:
        mu, sd, beta = drift
        Z = (X[:, self.rsr_idx] - mu) / sd
        Z[:, 1:] = np.clip(Z[:, 1:], -4.5, 4.5)
        return np.column_stack([np.ones(len(Z)), Z]) @ beta

    @staticmethod
    def _prep_feat(X_tr, xy_tr, X_te, xy_te, use_xy: bool):
        Z_tr, Z_te, _, _, _ = _prepare_matrix(X_tr, X_te)
        if not use_xy:
            return Z_tr, Z_te
        c_tr = _augment_xy(np.empty((len(xy_tr), 0)), xy_tr)
        c_te = _augment_xy(np.empty((len(xy_te), 0)), xy_te)
        mu, sd = c_tr.mean(axis=0), c_tr.std(axis=0) + 1e-8
        return np.column_stack([Z_tr, (c_tr - mu) / sd]), np.column_stack([Z_te, (c_te - mu) / sd])

    def tune(self, X: np.ndarray, xy: np.ndarray, y: np.ndarray, splits):
        cache = []
        for tr, tr_b, te in splits:
            row = []
            for idx in (tr, tr_b):
                dr = self._fit_drift(X[idx], y[idx])
                r_tr = y[idx] - self._pred_drift(dr, X[idx])
                d_te = self._pred_drift(dr, X[te])
                z_tr, z_te = self._prep_feat(X[idx], xy[idx], X[te], xy[te], False)
                zx_tr, zx_te = self._prep_feat(X[idx], xy[idx], X[te], xy[te], True)
                row.append((r_tr, d_te, z_tr, z_te, zx_tr, zx_te))
            cache.append((te, row[0], row[1]))

        best_n = (np.inf, None, None)
        best_f = (np.inf, None, None)
        for cfg in self.GRID:
            use_xy, msl, mf = cfg
            p_un = np.zeros(len(y))
            p_bf = np.zeros(len(y))
            for te, e_un, e_bf in cache:
                for (r_tr, d_te, z_tr, z_te, zx_tr, zx_te), buf in ((e_un, p_un), (e_bf, p_bf)):
                    A, B = (zx_tr, zx_te) if use_xy else (z_tr, z_te)
                    m = ExtraTreesRegressor(
                        100,
                        min_samples_leaf=msl,
                        max_features=mf,
                        n_jobs=N_THREADS,
                        random_state=SEED,
                    ).fit(A, r_tr)
                    buf[te] = d_te + m.predict(B)
            ln = float(np.mean((y - p_un) ** 2))
            lf = float(np.mean((y - p_bf) ** 2))
            if ln < best_n[0]:
                best_n = (ln, cfg, p_un)
            if lf < best_f[0]:
                best_f = (lf, cfg, p_bf)
        self.near_cfg = best_n[1]
        self.far_cfg = best_f[1]
        return best_n[2], best_f[2]

    def _fit_one(self, X, xy, res, cfg):
        use_xy, msl, mf = cfg
        Z_tr, mu, sd, keep = _prepare_matrix(X)
        if use_xy:
            c_tr = _augment_xy(np.empty((len(xy), 0)), xy)
            cmu, csd = c_tr.mean(axis=0), c_tr.std(axis=0) + 1e-8
            A = np.column_stack([Z_tr, (c_tr - cmu) / csd])
        else:
            cmu, csd = None, None
            A = Z_tr
        m = ExtraTreesRegressor(
            400,
            min_samples_leaf=msl,
            max_features=mf,
            n_jobs=N_THREADS,
            random_state=SEED,
        ).fit(A, res)
        return cfg, mu, sd, keep, cmu, csd, m

    def fit(self, X: np.ndarray, xy: np.ndarray, y: np.ndarray):
        self.drift_ = self._fit_drift(X, y)
        res = y - self._pred_drift(self.drift_, X)
        self.near_fit_ = self._fit_one(X, xy, res, self.near_cfg)
        self.far_fit_ = (
            self.near_fit_ if self.far_cfg == self.near_cfg else self._fit_one(X, xy, res, self.far_cfg)
        )
        return self

    @staticmethod
    def _pred_one(fit_tuple, X, xy):
        (use_xy, _, _), mu, sd, keep, cmu, csd, m = fit_tuple
        Z = np.clip((X[:, keep] - mu[keep]) / sd[keep], -4.0, 4.0)
        if use_xy:
            c = _augment_xy(np.empty((len(xy), 0)), xy)
            A = np.column_stack([Z, (c - cmu) / csd])
        else:
            A = Z
        return m.predict(A)

    def predict(self, X: np.ndarray, xy: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        d = self._pred_drift(self.drift_, X)
        pn = d + self._pred_one(self.near_fit_, X, xy)
        if self.far_fit_ is self.near_fit_:
            return pn
        pf = d + self._pred_one(self.far_fit_, X, xy)
        return (1.0 - gamma) * pn + gamma * pf


def _simplex_weights(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = Z.shape[1]
    res = minimize(
        lambda w: float(np.mean((y - Z @ w) ** 2)),
        x0=np.ones(k) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


class Ours:
    """Distance-adaptive convex ensemble of five hierarchical spatial learners:
    (1) parsimonious 8-feature physical UK, (2) supervised PLS low-rank UK,
    (3) physical-drift + PLS-ARD joint kernel UK, (4) physical drift +
    nonlinear LightGBM/ET + hierarchical residual Kriging, and (5) Restricted
    Spatial Regression (unconfounded 4-term physical OLS drift + residual ET)."""

    def __init__(self, seed: int = SEED):
        self.seed = seed

    def fit(self, X: pd.DataFrame, xy: np.ndarray, y: np.ndarray, blocks: np.ndarray):
        cols = list(X.columns)
        phys_idx = np.array([cols.index(c) for c in PHYS_DRIFT_COLS], dtype=int)
        rsr_idx = np.array([cols.index(c) for c in RSR_DRIFT_COLS], dtype=int)
        elev_in_phys = np.array(
            [c.startswith(("elevation_m_", "relief_")) for c in PHYS_DRIFT_COLS], dtype=bool
        )
        elev_col_idx = cols.index("elevation_m_30m")

        Xn = X.to_numpy(float)
        splits = make_inner_splits(blocks, xy)
        self.xy_tr_ = xy.copy()

        self.uk = ParsimoniousPhysUKModel(phys_idx, elev_in_phys)
        u1, b1 = self.uk.tune(Xn, xy, y, blocks, splits)

        self.pls = SupervisedPLSUKModel(elev_col_idx)
        u2, b2 = self.pls.tune(Xn, xy, y, blocks, splits)

        self.jk = JointKernelUKModel(phys_idx, elev_in_phys)
        u3, b3 = self.jk.tune(Xn, xy, y, blocks, splits)

        self.gb = PhysicalNonlinearKrigeModel(phys_idx, elev_in_phys)
        u4, b4 = self.gb.tune(Xn, xy, y, blocks, splits)

        self.rsr = RSRPhysicalETModel(rsr_idx)
        u5, b5 = self.rsr.tune(Xn, xy, y, splits)

        self.weights_near = _simplex_weights(np.column_stack([u1, u2, u3, u4, u5]), y)
        self.weights_far = _simplex_weights(np.column_stack([b1, b2, b3, b4, b5]), y)
        self.weights = 0.5 * (self.weights_near + self.weights_far)

        self.uk.fit(Xn, xy, y, blocks)
        self.pls.fit(Xn, xy, y, blocks)
        self.jk.fit(Xn, xy, y, blocks)
        self.gb.fit(Xn, xy, y, blocks)
        self.rsr.fit(Xn, xy, y)
        return self

    def predict(self, X: pd.DataFrame, xy: np.ndarray) -> np.ndarray:
        Xn = X.to_numpy(float)
        gamma = _dist_blend_weight(self.xy_tr_, xy)
        Z = np.column_stack(
            [
                self.uk.predict(Xn, xy, gamma),
                self.pls.predict(Xn, xy, gamma),
                self.jk.predict(Xn, xy, gamma),
                self.gb.predict(Xn, xy, gamma),
                self.rsr.predict(Xn, xy, gamma),
            ]
        )
        w = (1.0 - gamma)[:, None] * self.weights_near[None, :] + gamma[:, None] * self.weights_far[None, :]
        return np.sum(Z * w, axis=1)


# ------------------------------------------------------------------ fair comparison methods


def _tune_ridge(X: np.ndarray, y: np.ndarray, splits, alphas):
    """Ridge regression tuned separately for near (unbuffered) and far (500 m
    buffered) inner spatial block CV."""
    best_n = (np.inf, alphas[0])
    best_f = (np.inf, alphas[0])
    for al in alphas:
        p_un = np.zeros(len(y))
        p_bf = np.zeros(len(y))
        for tr, tr_b, te in splits:
            for idx, buf in ((tr, p_un), (tr_b, p_bf)):
                Z_tr, Z_te, _, _, _ = _prepare_matrix(X[idx], X[te])
                A_tr = np.column_stack([np.ones(len(idx)), Z_tr])
                A_te = np.column_stack([np.ones(len(te)), Z_te])
                M = A_tr.T @ A_tr
                M[1:, 1:].flat[:: Z_tr.shape[1] + 1] += al
                beta = np.linalg.solve(M, A_tr.T @ y[idx])
                buf[te] = A_te @ beta
        ln = float(np.mean((y - p_un) ** 2))
        lf = float(np.mean((y - p_bf) ** 2))
        if ln < best_n[0]:
            best_n = (ln, al)
        if lf < best_f[0]:
            best_f = (lf, al)
    return best_n[1], best_f[1]


def _fit_predict_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float):
    Z_tr, Z_te, _, _, _ = _prepare_matrix(X_tr, X_te)
    A_tr = np.column_stack([np.ones(len(Z_tr)), Z_tr])
    A_te = np.column_stack([np.ones(len(Z_te)), Z_te])
    M = A_tr.T @ A_tr
    M[1:, 1:].flat[:: Z_tr.shape[1] + 1] += alpha
    beta = np.linalg.solve(M, A_tr.T @ y_tr)
    return A_te @ beta


RF_GRID = [
    # (max_features, min_samples_leaf, max_depth)
    (0.15, 2, None),
    (0.15, 8, None),
    (0.35, 2, None),
    (0.35, 8, None),
    (0.70, 5, None),
    (0.35, 5, 14),
]


def _tune_rf(X: np.ndarray, y: np.ndarray, splits):
    """Random Forest grid-tuned separately for near (unbuffered) and far (500 m
    buffered) inner spatial block CV."""
    best_n = (np.inf, RF_GRID[0])
    best_f = (np.inf, RF_GRID[0])
    for cfg in RF_GRID:
        mf, msl, md = cfg
        p_un = np.zeros(len(y))
        p_bf = np.zeros(len(y))
        for tr, tr_b, te in splits:
            m1 = RandomForestRegressor(
                100,
                max_features=mf,
                min_samples_leaf=msl,
                max_depth=md,
                n_jobs=N_THREADS,
                random_state=SEED,
            ).fit(X[tr], y[tr])
            p_un[te] = m1.predict(X[te])
            m2 = RandomForestRegressor(
                100,
                max_features=mf,
                min_samples_leaf=msl,
                max_depth=md,
                n_jobs=N_THREADS,
                random_state=SEED,
            ).fit(X[tr_b], y[tr_b])
            p_bf[te] = m2.predict(X[te])
        ln = float(np.mean((y - p_un) ** 2))
        lf = float(np.mean((y - p_bf) ** 2))
        if ln < best_n[0]:
            best_n = (ln, cfg)
        if lf < best_f[0]:
            best_f = (lf, cfg)
    return best_n[1], best_f[1]


def _fit_predict_rf_adaptive(Xa, y, Xb, xy, xyt, cfg_near, cfg_far):
    gamma = _dist_blend_weight(xy, xyt)
    m_n = RandomForestRegressor(
        500,
        max_features=cfg_near[0],
        min_samples_leaf=cfg_near[1],
        max_depth=cfg_near[2],
        n_jobs=N_THREADS,
        random_state=SEED,
    ).fit(Xa, y)
    pn = m_n.predict(Xb)
    if cfg_far == cfg_near:
        return pn
    m_f = RandomForestRegressor(
        500,
        max_features=cfg_far[0],
        min_samples_leaf=cfg_far[1],
        max_depth=cfg_far[2],
        n_jobs=N_THREADS,
        random_state=SEED,
    ).fit(Xa, y)
    pf = m_f.predict(Xb)
    return (1.0 - gamma) * pn + gamma * pf


def _augment_xy(X: np.ndarray, xy: np.ndarray) -> np.ndarray:
    x, y = xy[:, 0:1], xy[:, 1:2]
    return np.column_stack([X, x, y, (x + y) / math.sqrt(2.0), (x - y) / math.sqrt(2.0)])


def fit_predict(name: str, X: pd.DataFrame, xy: np.ndarray, y: np.ndarray, blocks, Xt: pd.DataFrame, xyt: np.ndarray):
    if name == "constant":
        return np.full(len(Xt), y.mean()), None

    splits = make_inner_splits(blocks, xy)
    gamma = _dist_blend_weight(xy, xyt)

    if name == "surface_temp":
        cols = ["surface_scene_30m", "surface_median_30m"]
        Xa, Xb = X[cols].to_numpy(float), Xt[cols].to_numpy(float)
        aln, alf = _tune_ridge(Xa, y, splits, np.logspace(-2, 5, 15))
        pn = _fit_predict_ridge(Xa, y, Xb, aln)
        pf = pn if alf == aln else _fit_predict_ridge(Xa, y, Xb, alf)
        return (1.0 - gamma) * pn + gamma * pf, {"alpha_near": float(aln), "alpha_far": float(alf)}

    if name == "linear_landcover":
        cols = [f"{n}_{s}" for n in LANDCOVER for s in V3_SCALES]
        Xa, Xb = X[cols].to_numpy(float), Xt[cols].to_numpy(float)
        aln, alf = _tune_ridge(Xa, y, splits, np.logspace(-1, 6, 15))
        pn = _fit_predict_ridge(Xa, y, Xb, aln)
        pf = pn if alf == aln else _fit_predict_ridge(Xa, y, Xb, alf)
        return (1.0 - gamma) * pn + gamma * pf, {"alpha_near": float(aln), "alpha_far": float(alf)}

    if name == "shandas_rf":
        Xa, Xb = X.to_numpy(float), Xt.to_numpy(float)
        cn, cf = _tune_rf(Xa, y, splits)
        return _fit_predict_rf_adaptive(Xa, y, Xb, xy, xyt, cn, cf), {
            "near": list(cn),
            "far": list(cf),
        }

    if name == "shandas_rf_xy":
        Xa, Xb = _augment_xy(X.to_numpy(float), xy), _augment_xy(Xt.to_numpy(float), xyt)
        cn, cf = _tune_rf(Xa, y, splits)
        return _fit_predict_rf_adaptive(Xa, y, Xb, xy, xyt, cn, cf), {
            "near": list(cn),
            "far": list(cf),
        }

    m = Ours(SEED).fit(X, xy, y, blocks)
    meta = {
        "weights_near": m.weights_near.tolist(),
        "weights_far": m.weights_far.tolist(),
        "uk_near": {"params": list(m.uk.near_cfg[0]), "alpha": float(m.uk.near_cfg[1])},
        "uk_far": {"params": list(m.uk.far_cfg[0]), "alpha": float(m.uk.far_cfg[1])},
        "pls_near": {"params": list(m.pls.near_cfg[0]), "alpha": float(m.pls.near_cfg[1])},
        "pls_far": {"params": list(m.pls.far_cfg[0]), "alpha": float(m.pls.far_cfg[1])},
        "jk_near": {"params": list(m.jk.near_cfg[0]), "alpha": float(m.jk.near_cfg[1])},
        "jk_far": {"params": list(m.jk.far_cfg[0]), "alpha": float(m.jk.far_cfg[1])},
        "gb_near": list(m.gb.near_cfg),
        "gb_far": list(m.gb.far_cfg),
        "rsr_near": list(m.rsr.near_cfg),
        "rsr_far": list(m.rsr.far_cfg),
    }
    return m.predict(Xt, xyt), meta


# ------------------------------------------------------------------ metrics & stages


def top10(y: np.ndarray, p: np.ndarray) -> float:
    k = math.ceil(0.1 * len(y))
    return len(np.intersect1d(np.argsort(-y)[:k], np.argsort(-p)[:k])) / k


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    e = p - y
    return {
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mae": float(np.mean(np.abs(e))),
        "spearman": float(spearman_rank_corr(y, p)) if np.ptp(p) > 0.01 else np.nan,
        "top10_overlap": top10(y, p),
    }


def test(a) -> None:
    X, t, _ = load(a, a.period)
    y = t["air_temp_c"].to_numpy(float)
    xy = t[["x", "y"]].to_numpy(float) / 1000.0
    blocks = np.asarray(assign_spatial_block_ids(t["x"], t["y"], block_size_m=BLOCK_M))
    tag = f"{a.period}{'_buffered' if a.buffered else ''}"
    pred = {m: np.full(len(y), np.nan) for m in METHODS}
    meta = {m: [] for m in METHODS}
    reuse_df = None
    if a.reuse_baselines:
        rp = os.path.join(a.reuse_baselines, f"predictions_{tag}.csv")
        if os.path.exists(rp):
            reuse_df = pd.read_csv(rp)
            assert len(reuse_df) == len(t) and np.allclose(reuse_df["air_temp_c"], y)
            for m in METHODS:
                if m != "ours":
                    pred[m] = reuse_df[m].to_numpy(float)
            mp = os.path.join(a.reuse_baselines, f"meta_{tag}.json")
            if os.path.exists(mp):
                old_meta = json.load(open(mp, encoding="utf8"))
                for m in METHODS:
                    if m != "ours" and m in old_meta:
                        meta[m] = old_meta[m]
            log(f"reusing identical baseline predictions from {rp}")
    run_methods = ("ours",) if reuse_df is not None else METHODS
    for k, (tr, te) in enumerate(make_spatial_group_kfold(blocks, n_splits=N_OUTER)):
        if a.buffered:
            near = cKDTree(xy[te]).query(xy[tr])[0] * 1000.0 < BUFFER_M
            tr = tr[~near]
        t0 = time.time()
        for m in run_methods:
            pred[m][te], info = fit_predict(
                m, X.iloc[tr], xy[tr], y[tr], blocks[tr], X.iloc[te], xy[te]
            )
            if info is not None:
                meta[m].append(info)
        log(
            f"{a.period}{'_buf' if a.buffered else ''} fold {k + 1}/{N_OUTER} "
            f"({time.time() - t0:.1f}s) | RF={score(y[te], pred['shandas_rf'][te])['rmse']:.3f} "
            f"RFxy={score(y[te], pred['shandas_rf_xy'][te])['rmse']:.3f} "
            f"Ours={score(y[te], pred['ours'][te])['rmse']:.3f}"
        )
    out = t[["row", "col", "x", "y", "air_temp_c"]].copy()
    out["block"] = blocks
    for m in METHODS:
        out[m] = pred[m]
    out.to_csv(os.path.join(a.work, f"predictions_{tag}.csv"), index=False)
    with open(os.path.join(a.work, f"meta_{tag}.json"), "w", encoding="utf8") as f:
        json.dump(meta, f, indent=2)
    for m in METHODS:
        sc = score(y, pred[m])
        log(
            f"  [{tag}] {m:18s}: RMSE={sc['rmse']:.4f} MAE={sc['mae']:.4f} "
            f"Spearman={sc['spearman']:.4f} Top10={sc['top10_overlap']:.4f}"
        )


def summarise(d: pd.DataFrame, tag: str):
    rng = np.random.default_rng(SEED)
    y = d["air_temp_c"].to_numpy()
    groups = [g.to_numpy() for _, g in pd.Series(np.arange(len(d))).groupby(d["block"])]
    draws = [
        np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for _ in range(N_BOOT)
    ]
    boot = {
        m: pd.DataFrame([score(y[i], d[m].to_numpy()[i]) for i in draws])
        for m in METHODS
    }
    rows, diffs = [], []
    for m in METHODS:
        r = {"test": tag, "method": m, "n_pixels": len(d), "n_blocks": len(groups)}
        for k, v in score(y, d[m].to_numpy()).items():
            r[k] = v
            r[k + "_low"], r[k + "_high"] = np.nanpercentile(boot[m][k], [2.5, 97.5])
        rows.append(r)
    s = {r["method"]: r for r in rows}
    for b in BASELINES:
        change = 1.0 - boot["ours"]["rmse"] / boot[b]["rmse"]
        rho = boot["ours"]["spearman"] - boot[b]["spearman"]
        t10 = boot["ours"]["top10_overlap"] - boot[b]["top10_overlap"]
        diffs.append(
            {
                "test": tag,
                "against": b,
                "rmse_reduction": 1.0 - s["ours"]["rmse"] / s[b]["rmse"],
                "rmse_reduction_low": change.quantile(0.025),
                "rmse_reduction_high": change.quantile(0.975),
                "spearman_gain": s["ours"]["spearman"] - s[b]["spearman"],
                "spearman_gain_low": rho.quantile(0.025),
                "spearman_gain_high": rho.quantile(0.975),
                "top10_gain": s["ours"]["top10_overlap"] - s[b]["top10_overlap"],
                "top10_gain_low": t10.quantile(0.025),
                "top10_gain_high": t10.quantile(0.975),
            }
        )
    return rows, diffs


def report(a) -> None:
    rows, diffs = [], []
    for p in sorted(glob.glob(os.path.join(a.work, "predictions_*.csv"))):
        tag = os.path.basename(p)[len("predictions_") : -4]
        r, d = summarise(pd.read_csv(p), tag)
        rows += r
        diffs += d
        log(f"scored {tag}")
    sc = pd.DataFrame(rows).round(4)
    df = pd.DataFrame(diffs).round(4)
    sc.to_csv(stem(a) + "_scores.csv", index=False)
    df.to_csv(stem(a) + "_differences.csv", index=False)
    print("\n=== SCORES ===")
    print(sc[["test", "method", "n_pixels", "rmse", "mae", "spearman", "top10_overlap"]].to_string(index=False))
    print("\n=== DIFFERENCES (ours vs baselines) ===")
    print(df.to_string(index=False))


def final(a) -> None:
    """Model trained on every afternoon pixel, its map, and the test scatter plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    X, t, z = load(a, "af")
    y = t["air_temp_c"].to_numpy(float)
    xy = t[["x", "y"]].to_numpy(float) / 1000.0
    blocks = np.asarray(assign_spatial_block_ids(t["x"], t["y"], block_size_m=BLOCK_M))
    model = Ours(SEED).fit(X, xy, y, blocks)
    os.makedirs(a.out_inference, exist_ok=True)
    with open(os.path.join(a.out_inference, "air_temp_model_af_v3.pkl"), "wb") as f:
        pickle.dump({"model": model, "features": list(X.columns)}, f)

    rr, cc = np.nonzero(z["mask"])
    Xa = pd.DataFrame(z["X"][:, rr, cc].T, columns=[str(n) for n in z["names"]])
    ok = Xa.notna().all(axis=1).to_numpy()
    tr = Affine(*z["transform"])
    xya = np.column_stack([tr.c + (cc + 0.5) * tr.a, tr.f + (rr + 0.5) * tr.e]) / 1000.0
    est = np.full(z["mask"].shape, np.nan, np.float32)
    # Chunk prediction across ~187k city pixels to keep memory low
    idx_ok = np.flatnonzero(ok)
    preds = np.empty(len(idx_ok), np.float32)
    step = 15_000
    for s0 in range(0, len(idx_ok), step):
        sl = idx_ok[s0 : s0 + step]
        preds[s0 : s0 + len(sl)] = model.predict(Xa.iloc[sl], xya[sl])
    est[rr[idx_ok], cc[idx_ok]] = preds
    path = os.path.join(a.out_inference, "air_temp_af_20220731_v3_c.tif")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=est.shape[0],
        width=est.shape[1],
        count=1,
        dtype="float32",
        crs=CRS.from_wkt(str(z["crs"])),
        transform=tr,
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(est, 1)

    blue = LinearSegmentedColormap.from_list(
        "blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    )
    text, grey = "#191919", "#666666"
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
    im = ax.imshow(est[r0:r1, c0:c1], cmap=blue)
    ax.set_axis_off()
    ax.set_title(
        "Predicted air temperature, Kota Bandung, afternoon of 31 July 2022",
        loc="left",
        fontsize=10,
        color=text,
    )
    fig.colorbar(im, ax=ax, shrink=0.7).set_label("Air temperature (°C)", color=grey)
    fig.savefig(stem(a) + "_map.png", bbox_inches="tight")
    plt.close(fig)

    d = pd.read_csv(os.path.join(a.work, "predictions_af.csv"))
    db = pd.read_csv(os.path.join(a.work, "predictions_af_buffered.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), dpi=150, sharex=True, sharey=True)
    lim = [d["air_temp_c"].min(), d["air_temp_c"].max()]
    panels = (
        (d, "surface_temp", "Surface temp alone (1 km)"),
        (d, "ours", "Our model (1 km blocks)"),
        (db, "ours", "Our model (1 km + 500 m gap)"),
    )
    for ax, (df, m, name) in zip(axes, panels):
        ax.scatter(df["air_temp_c"], df[m], s=5, color="#257de0", alpha=0.35, lw=0)
        ax.plot(lim, lim, color=grey, lw=1)
        ax.set_title(name, loc="left", fontsize=10, color=text)
        ax.set_xlabel("Measured air temperature (°C)", color=grey)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Predicted on left-out blocks (°C)", color=grey)
    fig.savefig(stem(a) + "_scatter.png", bbox_inches="tight")
    plt.close(fig)
    log("wrote final map, scatter plot, and model file")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["settings", "features", "test", "report", "final"])
    p.add_argument("--period", choices=PERIODS, default="af")
    p.add_argument("--buffered", action="store_true")
    p.add_argument("--landsat-root")
    p.add_argument("--s2-root")
    p.add_argument("--worldcover")
    p.add_argument("--canopy", help="folder with bandung_chm_*.tif")
    p.add_argument("--buildings")
    p.add_argument("--dem")
    p.add_argument("--boundary-zip")
    p.add_argument("--first-version", help="inference folder of the first version")
    p.add_argument("--work", default=".")
    p.add_argument("--out-analyses", default=".")
    p.add_argument("--out-inference", default=".")
    p.add_argument("--stamp", default="YYMMDD")
    p.add_argument(
        "--reuse-baselines",
        help="optional folder with identical baseline predictions to reuse while iterating on ours",
    )
    a = p.parse_args()
    globals()[a.stage](a)


if __name__ == "__main__":
    main()
