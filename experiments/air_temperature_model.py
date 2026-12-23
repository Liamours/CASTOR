"""Task 1 (air_temperature_check): predict air temperature in Kota Bandung.

Pixel means of the Heat Watch traverses are predicted from mapped features and
tested on 1 km blocks left out of training. Four comparison methods run on the
same pixels and folds:

* ``surface_temp``: linear fit on Landsat surface temperature alone;
* ``linear_landcover``: ridge regression on land-cover shares;
* ``shandas_rf``: random forest on land-cover and reflectance features averaged
  at several distances, after Shandas et al. 2019 (10.3390/cli7010005);
* ``constant``: mean of the training pixels (reference only).

Our model averages three learners on multi-scale features and adds the spatial
pattern of the training residuals (Gaussian process on position). The weights
come from an inner block split, so the outer test blocks never affect a choice.

    python experiments/air_temperature_model.py settings --out-analyses DIR ...
    python experiments/air_temperature_model.py features --work DIR ...
    python experiments/air_temperature_model.py test --period af ...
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
import sys
import time
import warnings

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject
from scipy.ndimage import uniform_filter
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from castor_model.evaluation.regression import spearman_rank_corr  # noqa: E402
from castor_model.evaluation.splits import (  # noqa: E402
    assign_spatial_block_ids,
    make_spatial_group_kfold,
)

TASK = "air_temperature_check"
SEED = 20261223
BLOCK_M = 1000.0
N_OUTER, N_INNER, N_BOOT = 10, 5, 2000
PERIODS = ("af", "am", "pm")
SCALES = {"30m": 1, "150m": 5, "450m": 15, "990m": 33}
RF_SCALES = ("150m", "450m", "990m")
BASE = [
    "ndvi",
    "ndbi",
    "mndwi",
    "red",
    "nir08",
    "swir16",
    "swir22",
    "s1_vv_db",
    "s1_vh_db",
    "wc_10",
    "wc_30",
    "wc_40",
    "wc_50",
    "wc_60",
    "wc_80",
    "bld_presence",
    "bld_height_m",
    "elevation_m",
    "canopy",
    "surface_scene",
    "surface_median",
]
LANDCOVER = ["wc_10", "wc_30", "wc_40", "wc_50", "wc_60", "wc_80"]
METHODS = ("constant", "surface_temp", "linear_landcover", "shandas_rf", "ours")
BASELINES = ("surface_temp", "linear_landcover", "shandas_rf")
BUFFER_M = 500.0


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def stem(a):
    return os.path.join(a.out_analyses, f"{TASK}-{a.stamp}")


def settings(a):
    import scipy
    import sklearn

    d = {
        "task": TASK,
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recorded_before_results": True,
        "note": "Second version, after issue #1 was rewritten on 23 December 2026. "
        "The surface temperature ranking of the first version was already known.",
        "amendment": "A first run used Sentinel-2 reflectance, which covers 53% of the "
        "city, so 62% of the afternoon pixels were dropped and the map was half empty. "
        "Its linear method also failed numerically on a nearly constant column. "
        "Reflectance now comes from Landsat (June-September 2023-2025), all pixels are "
        "used, nearly constant columns are removed, and every test was run again. "
        "Methods, folds and pass bar did not change.",
        "target": "mean temp_c per 30 m pixel; pixels as in the first version",
        "test": f"{N_OUTER} folds of 1 km blocks (make_spatial_group_kfold)",
        "extra_test": f"same folds, training pixels within {BUFFER_M:.0f} m of a "
        "test pixel removed",
        "model_choice": f"stacking weights from {N_INNER} inner block folds",
        "features": BASE,
        "scales": list(SCALES),
        "methods": METHODS,
        "metrics": ["rmse", "mae", "spearman", "top10_overlap"],
        "interval": f"block bootstrap, {N_BOOT} draws, 95%",
        "pass_bar": "RMSE at least 10% below the best comparison method, higher "
        "Spearman, and the 95% interval of both differences excludes 0",
        "main_period": "af",
        "seed": SEED,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "rasterio": rasterio.__version__,
        },
    }
    with open(stem(a) + "_settings.json", "w", encoding="utf8") as f:
        json.dump(d, f, indent=2)


def smooth(x, size):
    if size == 1:
        return x
    ok = np.isfinite(x)
    num = uniform_filter(np.where(ok, x, 0.0).astype(float), size, mode="constant")
    den = uniform_filter(ok.astype(float), size, mode="constant")
    with np.errstate(all="ignore"):
        return np.where(den > 1e-6, num / den, np.nan).astype(np.float32)


def canopy_share(folder, shape, transform, crs):
    """Share of each pixel with canopy height of 2 m or more."""
    out = np.full(shape, np.nan, np.float32)
    for p in sorted(glob.glob(os.path.join(folder, "*_chm_*.tif"))):
        with rasterio.open(p) as src:
            f = 16
            h, w = src.height // f, src.width // f
            share = np.zeros((h, w), np.float32)
            for r in range(0, h, 128):
                n = min(128, h - r)
                win = rasterio.windows.Window(0, r * f, w * f, n * f)
                tall = (src.read(1, window=win) >= 2).reshape(n, f, w, f)
                share[r : r + n] = tall.mean(axis=(1, 3))
            dst = np.full(shape, np.nan, np.float32)
            reproject(
                share,
                dst,
                src_transform=src.transform * Affine.scale(f, f),
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=np.nan,
                resampling=Resampling.average,
            )
        out = np.where(np.isfinite(dst), dst, out)
    return out


def landsat_reflectance(root, shape, transform):
    """Median June-September 2023-2025 reflectance and three indices."""
    from concurrent.futures import ThreadPoolExecutor

    scenes = [
        d
        for d in sorted(
            glob.glob(os.path.join(root, "full", "bandung", "202[345]", "L*"))
        )
        if 6 <= int(os.path.basename(d)[21:23]) <= 9
    ]

    def read(job):
        d, band = job
        with rasterio.open(os.path.join(d, f"{os.path.basename(d)}_{band}.tif")) as src:
            assert src.shape == shape and src.transform.almost_equals(transform)
            return src.read(1)

    with ThreadPoolExecutor(8) as pool:
        clear = [
            (q & 0b11111) == 0
            for q in pool.map(read, [(d, "qa_pixel") for d in scenes])
        ]
        out = {}
        for band in ("green", "red", "nir08", "swir16", "swir22"):
            stack = np.stack(list(pool.map(read, [(d, band) for d in scenes])))
            x = np.where((stack > 0) & np.stack(clear), stack * 2.75e-5 - 0.2, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[band] = np.nanmedian(x, axis=0).astype(np.float32)
    g, r, n, s = (out[k] for k in ("green", "red", "nir08", "swir16"))
    with np.errstate(all="ignore"):
        out["ndvi"] = np.clip((n - r) / (n + r), -1, 1)
        out["ndbi"] = np.clip((s - n) / (s + n), -1, 1)
        out["mndwi"] = np.clip((g - s) / (g + s), -1, 1)
    log(f"{len(scenes)} Landsat scenes")
    return out


def features(a):
    z = np.load(a.gap_features)
    names = [str(n) for n in z["names"]]
    layers = {n: z["X"][i] for i, n in enumerate(names) if n in BASE}
    transform, crs = Affine(*z["transform"]), CRS.from_wkt(str(z["crs"]))
    layers |= landsat_reflectance(a.landsat_root, z["mask"].shape, transform)
    layers["canopy"] = canopy_share(a.canopy, z["mask"].shape, transform, crs)
    for key, path in (
        ("surface_scene", "surface_temp_20220802_c.tif"),
        ("surface_median", "surface_temp_median_jun_sep_2023_2025_c.tif"),
    ):
        with rasterio.open(os.path.join(a.first_version, path)) as src:
            x = src.read(1, masked=True).filled(np.nan)
            assert src.transform.almost_equals(transform)
        layers[key] = x
    out = {f"{n}_{s}": smooth(layers[n], k) for n in BASE for s, k in SCALES.items()}
    os.makedirs(a.work, exist_ok=True)
    np.savez(
        os.path.join(a.work, "features.npz"),
        X=np.stack(list(out.values())),
        names=np.array(list(out)),
        mask=z["mask"],
        transform=z["transform"],
        crs=z["crs"],
    )
    log(f"{len(out)} features")


def load(a, period):
    z = np.load(os.path.join(a.work, "features.npz"))
    t = pd.read_csv(os.path.join(a.first_version, f"pixel_table_{period}.csv"))
    X = pd.DataFrame(z["X"][:, t["row"], t["col"]].T, columns=z["names"])
    ok = X.notna().all(axis=1) & t["air_temp_c"].notna()
    if not ok.all():
        log(f"{period}: {int((~ok).sum())} of {len(ok)} pixels dropped")
    return X[ok].reset_index(drop=True), t[ok].reset_index(drop=True), z


def linear(alphas):
    """Ridge regression without columns that hardly vary in the training pixels."""
    return make_pipeline(VarianceThreshold(1e-6), StandardScaler(), RidgeCV(alphas))


def learners(seed):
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
    """Fit hyperparameters on 700 pixels, then condition on up to 3,000."""
    i = rng.choice(len(y), min(700, len(y)), replace=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(xy[i], y[i])
        gp.set_params(kernel=gp.kernel_, optimizer=None)
        j = rng.choice(len(y), min(3000, len(y)), replace=False)
        gp.fit(xy[j], y[j])
    return gp


class Ours:
    """Stack of three learners plus a Gaussian process on their residuals."""

    def __init__(self, seed=SEED):
        self.seed = seed

    def _fit_set(self, X, xy, y):
        m = learners(self.seed)
        for k in ("ridge", "trees", "forest"):
            m[k].fit(X, y)
        m["position"] = fit_gp(
            m["position"], xy, y - m["ridge"].predict(X), np.random.default_rng(SEED)
        )
        return m

    @staticmethod
    def _columns(m, X, xy):
        r = m["ridge"].predict(X)
        parts = np.array_split(xy, len(xy) // 10_000 + 1)
        position = np.concatenate([m["position"].predict(q) for q in parts])
        return np.column_stack(
            [
                r,
                m["trees"].predict(X),
                m["forest"].predict(X),
                r + position,
            ]
        )

    def fit(self, X, xy, y, blocks):
        Z = np.zeros((len(y), 4))
        for tr, te in make_spatial_group_kfold(blocks, n_splits=N_INNER):
            m = self._fit_set(X.iloc[tr], xy[tr], y[tr])
            Z[te] = self._columns(m, X.iloc[te], xy[te])
        mu = y.mean()
        w = nnls(Z - mu, y - mu)[0]
        self.weights, self.mean = w, mu
        self.models = self._fit_set(X, xy, y)
        return self

    def predict(self, X, xy):
        Z = self._columns(self.models, X, xy)
        return self.mean + (Z - self.mean) @ self.weights


def fit_predict(name, X, xy, y, blocks, Xt, xyt):
    if name == "constant":
        return np.full(len(Xt), y.mean()), None
    if name == "surface_temp":
        c = ["surface_median_30m"]
        return LinearRegression().fit(X[c], y).predict(Xt[c]), None
    if name == "linear_landcover":
        c = [f"{n}_{s}" for n in LANDCOVER for s in ("30m", "450m")]
        m = linear(np.logspace(-2, 4, 13))
        return m.fit(X[c], y).predict(Xt[c]), None
    if name == "shandas_rf":
        use = [*LANDCOVER, "ndvi", "red", "nir08", "bld_height_m", "elevation_m"]
        c = [f"{n}_{s}" for n in use for s in RF_SCALES]
        m = RandomForestRegressor(500, n_jobs=8, random_state=SEED)
        return m.fit(X[c], y).predict(Xt[c]), None
    m = Ours().fit(X, xy, y, blocks)
    return m.predict(Xt, xyt), m.weights


def top10(y, p):
    k = math.ceil(0.1 * len(y))
    return len(np.intersect1d(np.argsort(-y)[:k], np.argsort(-p)[:k])) / k


def score(y, p):
    e = p - y
    return {
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mae": float(np.mean(np.abs(e))),
        "spearman": float(spearman_rank_corr(y, p)) if np.ptp(p) > 0.01 else np.nan,
        "top10_overlap": top10(y, p),
    }


def test(a):
    from scipy.spatial import cKDTree

    X, t, _ = load(a, a.period)
    y, xy = t["air_temp_c"].to_numpy(), t[["x", "y"]].to_numpy() / 1000
    blocks = np.asarray(assign_spatial_block_ids(t["x"], t["y"], block_size_m=BLOCK_M))
    pred = {m: np.full(len(y), np.nan) for m in METHODS}
    weights = []
    for k, (tr, te) in enumerate(make_spatial_group_kfold(blocks, n_splits=N_OUTER)):
        if a.buffered:
            near = cKDTree(xy[te]).query(xy[tr])[0] * 1000 < BUFFER_M
            tr = tr[~near]
        for m in METHODS:
            pred[m][te], w = fit_predict(
                m, X.iloc[tr], xy[tr], y[tr], blocks[tr], X.iloc[te], xy[te]
            )
            if w is not None:
                weights.append(w.tolist())
        log(f"{a.period} fold {k + 1}")
    out = t[["row", "col", "x", "y", "air_temp_c"]].copy()
    out["block"] = blocks
    for m in METHODS:
        out[m] = pred[m]
    tag = f"{a.period}{'_buffered' if a.buffered else ''}"
    out.to_csv(os.path.join(a.work, f"predictions_{tag}.csv"), index=False)
    with open(os.path.join(a.work, f"weights_{tag}.json"), "w") as f:
        json.dump(weights, f)


def summarise(d, tag):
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
        change = 1 - boot["ours"]["rmse"] / boot[b]["rmse"]
        rho = boot["ours"]["spearman"] - boot[b]["spearman"]
        diffs.append(
            {
                "test": tag,
                "against": b,
                "rmse_reduction": 1 - s["ours"]["rmse"] / s[b]["rmse"],
                "rmse_reduction_low": change.quantile(0.025),
                "rmse_reduction_high": change.quantile(0.975),
                "spearman_gain": s["ours"]["spearman"] - s[b]["spearman"],
                "spearman_gain_low": rho.quantile(0.025),
                "spearman_gain_high": rho.quantile(0.975),
            }
        )
    return rows, diffs


def report(a):
    rows, diffs = [], []
    for p in sorted(glob.glob(os.path.join(a.work, "predictions_*.csv"))):
        tag = os.path.basename(p)[12:-4]
        r, d = summarise(pd.read_csv(p), tag)
        rows += r
        diffs += d
        log(f"scored {tag}")
    pd.DataFrame(rows).round(4).to_csv(stem(a) + "_scores.csv", index=False)
    pd.DataFrame(diffs).round(4).to_csv(stem(a) + "_differences.csv", index=False)


def final(a):
    """Model trained on every afternoon pixel, its map, and the test scatter plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    X, t, z = load(a, "af")
    y, xy = t["air_temp_c"].to_numpy(), t[["x", "y"]].to_numpy() / 1000
    blocks = np.asarray(assign_spatial_block_ids(t["x"], t["y"], block_size_m=BLOCK_M))
    model = Ours().fit(X, xy, y, blocks)
    os.makedirs(a.out_inference, exist_ok=True)
    with open(os.path.join(a.out_inference, "air_temp_model_af.pkl"), "wb") as f:
        pickle.dump(
            {
                "models": model.models,
                "weights": model.weights,
                "mean": model.mean,
                "features": list(X.columns),
            },
            f,
        )
    rr, cc = np.nonzero(z["mask"])
    Xa = pd.DataFrame(z["X"][:, rr, cc].T, columns=z["names"])
    ok = Xa.notna().all(axis=1).to_numpy()
    tr = Affine(*z["transform"])
    xya = np.column_stack([tr.c + (cc + 0.5) * tr.a, tr.f + (rr + 0.5) * tr.e]) / 1000
    est = np.full(z["mask"].shape, np.nan, np.float32)
    est[rr[ok], cc[ok]] = model.predict(Xa[ok], xya[ok])
    path = os.path.join(a.out_inference, "air_temp_af_20220731_c.tif")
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
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), dpi=150, sharex=True, sharey=True)
    lim = [d["air_temp_c"].min(), d["air_temp_c"].max()]
    for ax, (m, name) in zip(
        axes, (("surface_temp", "Surface temperature alone"), ("ours", "Our model"))
    ):
        ax.scatter(d["air_temp_c"], d[m], s=5, color="#257de0", alpha=0.35, lw=0)
        ax.plot(lim, lim, color=grey, lw=1)
        ax.set_title(name, loc="left", fontsize=10, color=text)
        ax.set_xlabel("Measured air temperature (°C)", color=grey)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Predicted on left-out blocks (°C)", color=grey)
    fig.savefig(stem(a) + "_scatter.png", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["settings", "features", "test", "report", "final"])
    p.add_argument("--period", choices=PERIODS, default="af")
    p.add_argument("--buffered", action="store_true")
    p.add_argument("--gap-features", help="bandung_features.npz from Task 2")
    p.add_argument("--landsat-root")
    p.add_argument("--canopy", help="folder with bandung_chm_*.tif")
    p.add_argument("--first-version", help="inference folder of the first version")
    p.add_argument("--work", default=".")
    p.add_argument("--out-analyses", default=".")
    p.add_argument("--out-inference", default=".")
    p.add_argument("--stamp", default="YYMMDD")
    a = p.parse_args()
    globals()[a.stage](a)


if __name__ == "__main__":
    main()
