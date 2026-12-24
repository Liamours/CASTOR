"""Task 2 (surface_temperature_gaps), second version: fill missing surface temperature.

Four tests, each with simple methods, LightGBM and one published method:

* ``cloud``: clear pixels of one date hidden under a cloud copied from another
  date. Published method: DINEOF (10.1016/j.ocemod.2004.08.001).
* ``area``: 2 km blocks without any date. Published method: random forest on
  reflectance, terrain and land cover plus interpolated residuals
  (10.1016/j.rse.2016.03.006).

In the ``area``, ``shape`` and ``city`` tests LightGBM and the random forest get the
same training rows and the same map features as our model. Their settings are chosen
on training rows only (``GRIDS``).
* ``shape``: the outline of the real Banjarmasin gap copied onto the other cities.
* ``city``: one city left out of training.

Measured and estimated values stay in separate files.

    python experiments/surface_temperature_model.py stack --city bandung ...
    python experiments/surface_temperature_model.py settings ...
    python experiments/surface_temperature_model.py cloud|area|shape|city ...
    python experiments/surface_temperature_model.py report|maps|distances ...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from castor_model.evaluation.splits import (  # noqa: E402
    assign_spatial_block_ids,
    make_spatial_group_kfold,
)
from castor_model.geospatial.landsat import mask_landsat_thermal  # noqa: E402

TASK = "surface_temperature_gaps"
CITIES = ("bandung", "jakarta", "medan", "banjarmasin", "makassar")
SKIP = {"LC08_L2SP_129057_20220920_02_T1"}
BANDS = ("blue", "green", "red", "nir08", "swir16", "swir22")
OVERPASS_UTC = 3
MIN_DATES = 3
SEED = 20261223
BLOCK_M, SHAPE_BLOCK_M = 2000.0, 4000.0
LEVEL = 0.90
CLEAR, CLOUDY = 0.80, (0.20, 0.80)
MAX_SCENES = 8
TREES = dict(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_lambda=1.0,
    objective="l1",
    random_state=SEED,
    verbose=-1,
)
ROWS = 150_000
WIDE = ("ndvi", "ndbi", "albedo", "wc_50", "wc_10", "wc_80", "bld_presence", "swir22")
SCALES = {"150m": 5, "450m": 15, "990m": 33}
BASIC = ("interpolation", "median", "median_shift", "lightgbm", "published")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def stem(a):
    return os.path.join(a.out_analyses, f"{TASK}-{a.stamp}")


def save_json(path, d):
    with open(path, "w", encoding="utf8") as f:
        json.dump(d, f, indent=2, default=float)


# ------------------------------------------------------------------ inputs


def stack(a):
    """Surface temperature per date, clouds per date and median reflectance."""
    z = np.load(os.path.join(a.first_work, f"{a.city}_features.npz"))
    mask = z["mask"]
    folders = []
    for kind in ("full", "cloudy"):
        for d in sorted(glob.glob(f"{a.landsat_root}/{kind}/{a.city}/202[345]/L*")):
            s = os.path.basename(d)
            if s not in SKIP and 6 <= int(s[21:23]) <= 9:
                folders.append((kind, d, s))

    def band(d, s, b):
        with rasterio.open(os.path.join(d, f"{s}_{b}.tif")) as src:
            assert src.shape == mask.shape, s
            return src.read(1)

    def read(job):
        _, d, s = job
        try:
            qa, lw = band(d, s, "qa_pixel"), band(d, s, "lwir11")
            _, lst = mask_landsat_thermal(lw, qa, nodata=0)
            clear = (qa & 0b11111) == 0
            sr = {}
            for b in BANDS:
                x = band(d, s, b)
                ok = clear & (x > 0)
                sr[b] = np.where(ok, x * 2.75e-5 - 0.2, np.nan).astype(np.float32)
            return s, lst.astype(np.float32)[mask], ~clear[mask], sr
        except rasterio.errors.RasterioIOError as e:
            log(f"skip {s}: {e}")
            return None

    with ThreadPoolExecutor(8) as pool:
        out = [r for r in pool.map(read, folders) if r]
    layers = {}
    for b in BANDS:
        x = np.stack([r[3][b] for r in out])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            layers[b] = np.nanmedian(x, axis=0).astype(np.float32)
    with open(a.weather.format(city=a.city), encoding="utf8") as f:
        h = json.load(f)["hourly"]
    air = dict(zip(h["time"], h["temperature_2m"]))
    days = [f"{r[0][17:21]}-{r[0][21:23]}-{r[0][23:25]}" for r in out]
    np.savez(
        os.path.join(a.work, f"{a.city}_stack.npz"),
        lst=np.stack([r[1] for r in out]),
        cloud=np.stack([r[2] for r in out]),
        scenes=np.array([r[0] for r in out]),
        air_temp=np.array([air[f"{d}T{OVERPASS_UTC:02d}:00"] for d in days], float),
        reflect=np.stack([layers[b] for b in BANDS]),
    )
    log(f"{a.city}: {len(out)} scenes")


def ratio(p, q):
    with np.errstate(all="ignore"):
        return np.clip((p - q) / (p + q), -1, 1).astype(np.float32)


def nan_mean(x, size):
    ok = np.isfinite(x)
    num = uniform_filter(np.where(ok, x, 0).astype(float), size, mode="constant")
    den = uniform_filter(ok.astype(float), size, mode="constant")
    with np.errstate(all="ignore"):
        return np.where(den > 1e-6, num / den, np.nan).astype(np.float32)


class City:
    """Everything known about one city, one row per pixel inside its boundary."""

    def __init__(self, a, name, by_date=False):
        z = np.load(os.path.join(a.first_work, f"{name}_features.npz"))
        s = np.load(os.path.join(a.work, f"{name}_stack.npz"))
        self.name, self.mask = name, z["mask"]
        self.transform, self.crs = z["transform"], str(z["crs"])
        self.row, self.col = np.nonzero(self.mask)
        t = self.transform
        self.x = t[2] + (self.col + 0.5) * t[0]
        self.y = t[5] + (self.row + 0.5) * t[4]
        self.xy = np.column_stack([self.x, self.y])
        if by_date:
            self.lst, self.cloud = s["lst"], s["cloud"]
        self.median = z["measured_all"][self.mask]
        self.dates = z["dates_all"][self.mask]
        self.known = np.isfinite(self.median) & (self.dates >= MIN_DATES)
        self.air = float(np.median(s["air_temp"]))
        grid = {n: z["X"][i] for i, n in enumerate(map(str, z["names"]))}
        r = dict(zip(BANDS, s["reflect"]))
        grid = {k: v for k, v in grid.items() if not k.startswith("s2_")}
        grid |= r
        grid["ndvi"] = ratio(r["nir08"], r["red"])
        grid["ndbi"] = ratio(r["swir16"], r["nir08"])
        grid["mndwi"] = ratio(r["green"], r["swir16"])
        grid["albedo"] = (
            0.356 * r["blue"]
            + 0.130 * r["red"]
            + 0.373 * r["nir08"]
            + 0.085 * r["swir16"]
            + 0.072 * r["swir22"]
            - 0.0018
        )
        self.basic = sorted(grid)
        for n in WIDE:
            for tag, size in SCALES.items():
                grid[f"{n}_{tag}"] = nan_mean(grid[n], size)
        e = grid["elevation_m"]
        grid["relief_990m"] = e - nan_mean(e, 33)
        self.all = sorted(grid)
        self.X = pd.DataFrame({k: grid[k][self.mask] for k in self.all})


# ------------------------------------------------------------------ methods


def gbm(X, y, rng, rows=ROWS, **extra):
    import lightgbm as lgb

    if len(y) > rows:
        i = rng.choice(len(y), rows, replace=False)
        X, y = X.iloc[i], y[i]
    p = {**TREES, "n_jobs": int(os.environ.get("CASTOR_THREADS", 8)), **extra}
    return lgb.LGBMRegressor(**p).fit(X, y)


def forest(X, y, rng, rows=40_000, trees=200, **extra):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    if len(y) > rows:
        i = rng.choice(len(y), rows, replace=False)
        X, y = X.iloc[i], y[i]
    n = int(os.environ.get("CASTOR_THREADS", 8))
    p = {"min_samples_leaf": 3, "n_jobs": n, "random_state": SEED, **extra}
    empty = SimpleImputer(strategy="constant", fill_value=-9999)
    return make_pipeline(empty, RandomForestRegressor(trees, **p)).fit(X, y)


# Settings tried for the comparison methods. The first of each list is what the
# version of 23 December used.
GRIDS = {
    "lightgbm": [
        {},
        {"num_leaves": 127, "min_child_samples": 20},
        {"num_leaves": 31, "min_child_samples": 200},
        {"learning_rate": 0.02, "n_estimators": 1200},
    ],
    "published": [
        {},
        {"max_features": 0.33},
        {"max_features": 0.33, "min_samples_leaf": 1},
        {"max_features": 0.33, "min_samples_leaf": 10},
    ],
}
TUNE_ROWS = 40_000


def choose(folds, rng):
    """(MAE, setting) of each comparison method with the lowest MAE on ``folds``.

    ``folds`` holds (X, y, X of the check rows, y of the check rows), all of them
    training rows of the outer test.
    """
    best = {}
    for name, fit in (("lightgbm", gbm), ("published", forest)):
        tried = []
        for p in GRIDS[name]:
            wrong = [
                np.abs(fit(X, y, rng, rows=TUNE_ROWS, **p).predict(Z) - t).mean()
                for X, y, Z, t in folds
            ]
            tried.append((float(np.mean(wrong)), p))
        best[name] = min(tried, key=lambda r: r[0])
    return best


def idw(xy, v, target, k=12):
    """Inverse-distance interpolation; returns values and distance to the nearest."""
    d, i = cKDTree(xy).query(target, k=min(k, len(v)), workers=8)
    w = 1 / np.maximum(d, 1.0) ** 2
    return (w * v[i]).sum(1) / w.sum(1), d[:, 0]


def smooth(c, v, ok, sigma):
    """Gaussian mean of the visible values around every city pixel."""
    g, m = np.zeros(c.mask.shape), np.zeros(c.mask.shape)
    g[c.row[ok], c.col[ok]], m[c.row[ok], c.col[ok]] = v[ok], 1
    num, den = (gaussian_filter(q, sigma, truncate=3)[c.mask] for q in (g, m))
    with np.errstate(all="ignore"):
        return np.where(den > 1e-9, num / den, v[ok].mean())


def dineof(x, seen, rng, modes=12, rounds=40):
    """Fill a scene x pixel matrix with empirical orthogonal functions.

    The number of modes is chosen on 3% of the visible values, as published.
    """
    mean = np.where(seen, x, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nan_to_num(np.nanmean(mean, axis=0), nan=np.nanmean(mean))
    y = np.where(seen, x - mean, 0).astype(np.float32)
    check = seen & (rng.random(seen.shape) < 0.03)

    def run(fit, stop):
        f, best = np.where(fit, y, 0).astype(np.float32), (np.inf, 1)
        for k in range(1, stop + 1):
            old = np.inf
            for _ in range(rounds):
                v = np.linalg.eigh((f @ f.T).astype(float))[1][:, -k:]
                r = (v.astype(np.float32) @ (v.T.astype(np.float32) @ f)).astype(
                    np.float32
                )
                f = np.where(fit, y, r)
                e = float(np.sqrt(np.mean((r[check] - y[check]) ** 2)))
                if abs(old - e) < 1e-3:
                    break
                old = e
            if e < best[0]:
                best = (e, k)
            elif k > best[1] + 2:
                break
        return f, best[1]

    limit = min(modes, len(x) - 1)
    k = run(seen & ~check, limit)[1]
    return run(seen, k)[0] + mean, k


def interval(score, level=LEVEL):
    """Conformal multiplier from absolute errors divided by expected errors."""
    n = len(score)
    return float(np.quantile(score, min(1, np.ceil((n + 1) * level) / n)))


# ------------------------------------------------------------------ tests


def cloud(a):
    """Hide clear pixels under clouds copied from other dates."""
    c, rng = (
        City(a, a.city, by_date=True),
        np.random.default_rng([SEED, CITIES.index(a.city)]),
    )
    use = c.known
    lst, clouds = c.lst[:, use], c.cloud[:, use]
    seen = np.isfinite(lst)
    clear, cover = seen.mean(1), clouds.mean(1)
    good = np.flatnonzero(clear >= CLEAR)
    donors = np.flatnonzero((cover >= CLOUDY[0]) & (cover <= CLOUDY[1]))
    good = rng.permutation(good)[: 2 * MAX_SCENES]
    role = {int(s): ("test" if i % 2 == 0 else "train") for i, s in enumerate(good)}
    visible, hidden = seen.copy(), {}
    for s in good:
        d = int(rng.choice(donors[donors != s]))
        h = clouds[d] & seen[s]
        visible[s] &= ~h
        hidden[int(s)] = (h, d)
    log(f"{c.name}: {len(good)} clear dates, {len(donors)} clouds")
    x = np.where(visible, lst, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(x, axis=0)
    median = np.where(np.isfinite(median), median, np.nanmedian(median))
    eof, k = dineof(lst, visible, rng)
    log(f"{c.name}: DINEOF with {k} modes")
    X, xy = c.X[use].reset_index(drop=True), c.xy[use]
    rows = []
    sub = City.__new__(City)
    sub.mask, sub.row, sub.col = c.mask, c.row[use], c.col[use]
    for s in good:
        s = int(s)
        h, d = hidden[s]
        v = visible[s]
        if h.sum() < 200 or v.sum() < 200:
            continue
        gone = lst[s] - median
        shift = gone[v].mean()
        grid = np.full(c.mask.shape, False)
        grid[sub.row, sub.col] = True
        local = City.__new__(City)
        local.mask, local.row, local.col = grid, sub.row, sub.col
        i = np.flatnonzero(h)
        pick = np.sort(rng.choice(i, min(len(i), 20_000), replace=False))
        near, dist = idw(xy[v], lst[s][v], xy[pick])
        near_gone, _ = idw(xy[v], gone[v], xy[pick])
        tree = gbm(X[c.basic][v], lst[s][v], rng, rows=40_000, n_estimators=300)
        f = {
            "scene": s,
            "role": role[s],
            "donor": d,
            "pixel": pick,
            "truth": lst[s][pick],
            "interpolation": near,
            "median": median[pick],
            "median_shift": median[pick] + shift,
            "lightgbm": tree.predict(X[c.basic].iloc[pick]),
            "published": eof[s][pick],
            "near_gone": near_gone,
            "distance": dist,
            "shift": shift,
            "seen_share": v.mean(),
            "dates": visible[:, pick].sum(0),
        }
        for g in (4, 16, 64):
            f[f"smooth_{g}"] = smooth(local, np.where(v, gone, 0), v, g)[pick]
        t = pd.DataFrame(f)
        for n in ("ndvi", "ndbi", "albedo", "elevation_m", "wc_50", "wc_80"):
            t[n] = X[n].to_numpy()[pick]
        rows.append(t)
    t = pd.concat(rows, ignore_index=True)
    t.insert(0, "city", c.name)
    t.to_pickle(os.path.join(a.work, f"cloud_{c.name}.pkl"))
    log(f"{c.name}: {len(t)} hidden values kept")


def cloud_ours(a):
    """Combine the partial estimates; learned on other dates than the test dates."""
    t = pd.concat(
        [pd.read_pickle(p) for p in glob.glob(os.path.join(a.work, "cloud_*.pkl"))],
        ignore_index=True,
    )
    rng = np.random.default_rng(SEED)
    base = t["median"] + t.near_gone
    F = pd.DataFrame(
        {
            "near_gone": t.near_gone,
            "eof_minus": t.published - base,
            "tree_minus": t.lightgbm - base,
            "near_minus": t.interpolation - base,
            "shift_minus": t["shift"] - t.near_gone,
            **{f"s{g}": t[f"smooth_{g}"] - t.near_gone for g in (4, 16, 64)},
            **{n: t[n] for n in ("distance", "seen_share", "dates", "ndvi", "ndbi")},
            **{n: t[n] for n in ("albedo", "wc_50", "wc_80")},
        }
    )
    y = (t.truth - base).to_numpy()
    train = (t.role == "train").to_numpy()
    group = pd.factorize(t.city + t.scene.astype(str))[0]
    small = dict(n_estimators=300, num_leaves=31, min_child_samples=200)
    tr = np.flatnonzero(train)
    out = np.full(len(t), np.nan)
    for i, j in make_spatial_group_kfold(group[tr], n_splits=5):
        m = gbm(F.iloc[tr[i]], y[tr[i]], rng, **small)
        out[tr[j]] = m.predict(F.iloc[tr[j]])
    miss = np.abs(y - out)
    spread = gbm(F.iloc[tr], miss[tr], rng, **small)
    e = np.maximum(spread.predict(F), 0.1)
    q = interval(miss[tr] / e[tr])
    m = gbm(F.iloc[tr], y[tr], rng, **small)
    t["ours"] = base + m.predict(F)
    t["half_width"] = q * e
    test = t[~train]
    keep = ["city", "scene", "pixel", "truth", *BASIC, "ours", "half_width"]
    test = test[keep].assign(group=test.city + "_" + test.scene.astype(str))
    test.to_pickle(os.path.join(a.work, "result_cloud.pkl"))
    log(f"cloud: {len(test)} test values, interval factor {q:.2f}")


def context(c, v, ok):
    """What the visible values around each pixel say about ``v``."""
    near, dist = idw(c.xy[ok], v[ok], c.xy)
    out = {"near": near, "distance": dist}
    for g in (5, 15, 45):
        out[f"smooth_{g}"] = smooth(c, np.where(ok, v, 0), ok, g)
    return pd.DataFrame(out)


def elsewhere(a, target):
    """A sample of known pixels from the other cities."""
    rng, X, y = np.random.default_rng(SEED), [], []
    for k in CITIES:
        if k == target:
            continue
        c = City(a, k)
        i = np.flatnonzero(c.known)
        i = rng.choice(i, min(len(i), ROWS // 8), replace=False)
        X.append(c.X.iloc[i])
        y.append(c.median[i])
    return pd.concat(X, ignore_index=True), np.concatenate(y)


def fill(c, others, hide, block_m, seed, methods=True):
    """Estimate ``hide`` pixels of one city from every other known pixel.

    Two steps: LightGBM on all cities, then a second LightGBM that also sees the
    errors of the first around each pixel. Every training row gets these errors
    from blocks it does not belong to. Returns a table for the hidden pixels.
    """
    rng = np.random.default_rng(seed)
    see = c.known & ~hide
    Xo, yo = others
    i = np.flatnonzero(see)
    y = c.median

    def first(rows):
        s = rows if len(rows) <= ROWS else rng.choice(rows, ROWS, replace=False)
        return gbm(pd.concat([c.X.iloc[s], Xo]), np.r_[y[s], yo], rng, rows=2 * ROWS)

    blocks = np.asarray(assign_spatial_block_ids(c.x[i], c.y[i], block_size_m=block_m))
    folds = [(i[p], i[q]) for p, q in make_spatial_group_kfold(blocks, n_splits=5)]
    p1 = np.full(len(y), np.nan)
    for p, q in folds:
        p1[q] = first(p).predict(c.X.iloc[q])
    final = first(i)
    target_rows = np.flatnonzero(hide)
    p1[target_rows] = final.predict(c.X.iloc[target_rows])
    miss = np.where(see, y - p1, 0)
    parts = []
    for p, q in [*folds, (i, target_rows)]:
        ok = np.zeros(len(y), bool)
        ok[p] = True
        e, v = context(c, miss, ok), context(c, np.where(see, y, 0), ok)
        z = pd.concat([e.add_prefix("miss_"), v.add_prefix("value_")], axis=1)
        parts.append(z.iloc[q].set_index(pd.Index(q)))
    ctx = pd.concat(parts)
    ctx["first"] = p1[ctx.index]
    F = pd.concat([ctx, c.X.iloc[ctx.index].set_index(ctx.index)], axis=1)
    goal = y - p1
    small = dict(n_estimators=300, num_leaves=31, min_child_samples=100)
    p2 = np.full(len(y), np.nan)
    for p, q in folds:
        p2[q] = gbm(F.loc[p], goal[p], rng, **small).predict(F.loc[q])
    err = np.abs(goal - p2)
    spread = gbm(F.loc[i], err[i], rng, **small)
    factor = interval(err[i] / np.maximum(spread.predict(F.loc[i]), 0.1))
    m2 = gbm(F.loc[i], goal[i], rng, **small)
    r = pd.DataFrame({"pixel": target_rows, "truth": y[target_rows]})
    r["ours"] = p1[target_rows] + m2.predict(F.loc[target_rows])
    r["half_width"] = factor * np.maximum(spread.predict(F.loc[target_rows]), 0.1)
    r["distance"] = ctx.loc[target_rows, "value_distance"].to_numpy()
    if methods:
        r["interpolation"] = ctx.loc[target_rows, "value_near"].to_numpy()
        r["lightgbm"], r["published"] = baselines(c, others, folds, i, target_rows)
    return r


def baselines(c, others, folds, i, target):
    """LightGBM, and a random forest plus interpolated residuals (published method).

    Both get the training rows and map features of the first step of our model. The
    residual of a training pixel comes from a forest that did not see its block.
    """
    rng, y, (Xo, yo) = np.random.default_rng(SEED), c.median, others

    def rows(p):
        s = p if len(p) <= ROWS else rng.choice(p, ROWS, replace=False)
        return pd.concat([c.X.iloc[s], Xo]), np.r_[y[s], yo]

    checks = []
    for p, q in folds[:2]:
        q = rng.choice(q, min(len(q), 20_000), replace=False)
        checks.append((*rows(p), c.X.iloc[q], y[q]))
    best = choose(checks, rng)
    log(f"{c.name}: {best}")
    best = {k: p for k, (_, p) in best.items()}
    tree = gbm(*rows(i), rng, rows=2 * ROWS, **best["lightgbm"])
    left = np.full(len(y), np.nan)
    for p, q in folds:
        m = forest(*rows(p), rng, rows=2 * ROWS, trees=100, **best["published"])
        left[q] = y[q] - m.predict(c.X.iloc[q])
    m = forest(*rows(i), rng, rows=2 * ROWS, **best["published"])
    return (
        tree.predict(c.X.iloc[target]),
        m.predict(c.X.iloc[target]) + idw(c.xy[i], left[i], c.xy[target])[0],
    )


def area(a):
    """Blocks of 2 km without any date."""
    c, others = City(a, a.city), elsewhere(a, a.city)
    i = np.flatnonzero(c.known)
    blocks = np.asarray(assign_spatial_block_ids(c.x[i], c.y[i], block_size_m=BLOCK_M))
    rows = []
    for n, (_, q) in enumerate(make_spatial_group_kfold(blocks, n_splits=5)):
        part = os.path.join(a.work, f"part_area_{a.city}_{n}.pkl")
        if os.path.exists(part):
            rows.append(pd.read_pickle(part))
            continue
        hide = np.zeros(len(c.x), bool)
        hide[i[q]] = True
        r = fill(c, others, hide, BLOCK_M, SEED + n)
        r["group"] = [f"{a.city}_{b}" for b in blocks[q]]
        r.to_pickle(part)
        rows.append(r)
        log(f"area {a.city} fold {n + 1}")
    r = pd.concat(rows).assign(city=a.city)
    r.to_pickle(os.path.join(a.work, f"result_area_{a.city}.pkl"))


def shape(a):
    """The outline of the Banjarmasin gap, centred on another city."""
    b, c = City(a, "banjarmasin"), City(a, a.city)
    gap = np.zeros(b.mask.shape, bool)
    none = b.dates == 0
    gap[b.row[none], b.col[none]] = True
    gap = gap[b.row.min() : b.row.max() + 1, b.col.min() : b.col.max() + 1]
    r0 = c.row - (c.row.min() + c.row.max()) // 2 + gap.shape[0] // 2
    c0 = c.col - (c.col.min() + c.col.max()) // 2 + gap.shape[1] // 2
    hide = gap[r0 % gap.shape[0], c0 % gap.shape[1]] & c.known
    r = fill(c, elsewhere(a, a.city), hide, SHAPE_BLOCK_M, SEED)
    x, y = c.x[r.pixel], c.y[r.pixel]
    g = np.asarray(assign_spatial_block_ids(x, y, block_size_m=BLOCK_M))
    r["group"] = [f"{a.city}_{v}" for v in g]
    r.assign(city=a.city).to_pickle(os.path.join(a.work, f"result_shape_{a.city}.pkl"))
    log(f"shape {a.city}: {hide.sum()} of {c.known.sum()} pixels hidden")


def relative(c, columns):
    """Features that keep their meaning in a city never seen before."""
    X = c.X[columns]
    lo, hi = X.quantile(0.05), X.quantile(0.95)
    own = ((X - X.median()) / (hi - lo).clip(lower=1e-3)).clip(-3, 3)
    return pd.concat([X, own.add_prefix("own_")], axis=1)


def city_baselines(cities, rel, take, train, test, i):
    """LightGBM and the random forest for a left-out city, with our inputs.

    The settings, and the choice between the temperature itself and its difference
    from the ERA5 air temperature, come from leaving out one training city in turn.
    """
    rng = np.random.default_rng(SEED)

    def rows(names, minus_air):
        y = [cities[j].median[take[j]] - minus_air * cities[j].air for j in names]
        return pd.concat([rel[j].iloc[take[j]] for j in names]), np.concatenate(y)

    options = {}
    for minus_air in (0, 1):
        folds = [
            (*rows([m for m in train if m != j], minus_air), *rows([j], minus_air))
            for j in train
        ]
        options[minus_air] = choose(folds, rng)
    out = {}
    for name, fit in (("lightgbm", gbm), ("published", forest)):
        minus_air = min(options, key=lambda v: options[v][name][0])
        p = options[minus_air][name][1]
        log(f"city {test}, {name}: minus air {minus_air}, {p}")
        m = fit(*rows(train, minus_air), rng, rows=ROWS, **p)
        Z = rel[test].iloc[i]
        out[name] = m.predict(Z) + minus_air * cities[test].air
    return out


def city(a):
    """Leave one city out. Ours predicts the difference from the ERA5 air
    temperature, so the level of a new city comes from its own weather."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cities = {k: City(a, k) for k in CITIES}
    rng = np.random.default_rng(SEED)
    no_level = [n for n in cities["bandung"].all if n != "elevation_m"]
    take, rel = {}, {}
    for k, c in cities.items():
        i = np.flatnonzero(c.known)
        take[k] = rng.choice(i, min(len(i), 40_000), replace=False)
        rel[k] = relative(c, no_level)

    def ours(train, test):
        X = pd.concat([rel[k].iloc[take[k]] for k in train])
        y = np.concatenate([cities[k].median[take[k]] - cities[k].air for k in train])
        fill_na = X.median()
        ridge = make_pipeline(StandardScaler(), RidgeCV(np.logspace(1, 6, 11)))
        ridge.fit(X.fillna(fill_na), y)
        tree = gbm(X, y, rng, min_child_samples=200)
        Z = rel[test]
        lo, hi = np.quantile(y, [0.001, 0.999])
        flat = np.clip(ridge.predict(Z.fillna(fill_na)), lo, hi)
        return cities[test].air + (flat + tree.predict(Z)) / 2

    for k in CITIES:
        c, train = cities[k], [j for j in CITIES if j != k]
        pred = ours(train, k)
        miss = []
        for j in train:
            p = ours([m for m in train if m != j], j)
            miss.append(np.abs(cities[j].median[take[j]] - p[take[j]]))
        half = interval(np.concatenate(miss))
        i = np.flatnonzero(c.known)
        fair = city_baselines(cities, rel, take, train, k, i)
        y = np.concatenate([cities[j].median[take[j]] for j in train])
        r = pd.DataFrame({"pixel": i, "truth": c.median[i], "ours": pred[i]})
        r["half_width"] = half
        r["training_mean"] = y.mean()
        r["lightgbm"], r["published"] = fair["lightgbm"], fair["published"]
        g = assign_spatial_block_ids(c.x[i], c.y[i], block_size_m=BLOCK_M)
        r["group"] = [f"{k}_{v}" for v in np.asarray(g)]
        r.assign(city=k).to_pickle(os.path.join(a.work, f"result_city_{k}.pkl"))
        log(f"city {k} left out")


def settings(a):
    import lightgbm
    import scipy
    import sklearn

    d = {
        "task": TASK,
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recorded_before_results": True,
        "note": "Second version, after issue #1 was rewritten on 23 December 2026. "
        "Scores of the first version (LightGBM only) were already known: spatial MAE "
        "0.89 to 1.82 C, and Bandung 4.2 C too warm when left out.",
        "target": "June-September 2023-2025, full and cloudy folders; the cloud test "
        "uses single dates, the other tests use the median of at least 3 dates",
        "tests": {
            "cloud": f"dates with at least {CLEAR:.0%} clear pixels, up to "
            f"{MAX_SCENES} for training and {MAX_SCENES} for testing per city, each "
            "under the cloud of another date that covers 20 to 80%; up to 20,000 "
            "hidden pixels per date",
            "area": "5 folds of 2 km blocks",
            "shape": "outline of the Banjarmasin gap centred on the other four cities",
            "city": "each city left out once",
        },
        "methods": {
            "interpolation": "inverse distance, 12 nearest visible pixels",
            "median": "median of the visible dates of the pixel (cloud test only; a "
            "pixel without any date has no median)",
            "median_shift": "the same plus the mean difference of the date",
            "training_mean": "mean of the training cities (city test only)",
            "lightgbm": TREES,
            "published": "cloud: DINEOF, 10.1016/j.ocemod.2004.08.001; other tests: "
            "random forest with interpolated residuals, 10.1016/j.rse.2016.03.006 "
            "(no residuals in a city without measurements)",
        },
        "interval": "90%, conformal, from training folds only",
        "difference": "95% interval from 1,000 draws of blocks (or dates)",
        "pass_bar": "MAE at least 10% below the best other method in each test, and "
        "the 90% interval covers 85 to 95%",
        "comparison": "area, shape and city: LightGBM and the random forest get the "
        "training rows and map features of our model; settings chosen on training "
        "rows only; residuals of the forest from blocks it did not see",
        "grids": GRIDS,
        "amendment": "Results of 23 December were known. There the comparison methods "
        "had fewer rows and features, and the residuals of the forest came partly "
        "from its own training rows. Data, splits, scores, pass bar and our model are "
        "unchanged. The second attempt at the left-out city (a weighted mean, worse "
        "than LightGBM) is in the files of 23 December and was not repeated.",
        "prithvi": "not run: DINEOF and the random forest are the published methods",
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
    save_json(stem(a) + "_settings.json", d)


def score(y, p):
    e = p - y
    return {
        "mae": np.abs(e).mean(),
        "rmse": np.sqrt((e**2).mean()),
        "r2": 1 - (e**2).sum() / ((y - y.mean()) ** 2).sum(),
        "bias": e.mean(),
    }


def report(a):
    rows, versus = [], []
    for test in ("cloud", "area", "shape", "city"):
        files = glob.glob(os.path.join(a.work, f"result_{test}*.pkl"))
        if not files:
            continue
        d = pd.concat([pd.read_pickle(p) for p in files], ignore_index=True)
        names = [m for m in (*BASIC, "training_mean", "ours") if m in d]
        for where in ("all", *CITIES):
            s = d.city == where if where != "all" else np.ones(len(d), bool)
            if not s.any():
                continue
            t = d[s]
            for m in names:
                r = {"test": test, "city": where, "method": m, "n": int(s.sum())}
                r |= score(t.truth.to_numpy(), t[m].to_numpy())
                if m.startswith("ours"):
                    half = t[m.replace("ours", "half_width")]
                    r["coverage_90"] = ((t.truth - t[m]).abs() <= half).mean()
                    r["mean_half_width"] = half.mean()
                rows.append(r)
            err = t[names].sub(t.truth, axis=0).abs().groupby(t.group).sum()
            n = t.groupby("group").size()
            best = min(
                (m for m in names if not m.startswith("ours")),
                key=lambda m: err[m].sum(),
            )
            rng = np.random.default_rng(SEED)
            i = rng.integers(0, len(n), (1000, len(n)))
            e = err.to_numpy()[i].sum(1)
            for m in (m for m in names if m.startswith("ours")):
                cut = 1 - e[:, names.index(m)] / e[:, names.index(best)]
                versus.append(
                    {
                        "test": test,
                        "city": where,
                        "method": m,
                        "best_other": best,
                        "mae_reduction": 1 - err[m].sum() / err[best].sum(),
                        "low": np.quantile(cut, 0.025),
                        "high": np.quantile(cut, 0.975),
                        "groups": len(n),
                    }
                )
    s, v = pd.DataFrame(rows), pd.DataFrame(versus)
    s.round(4).to_csv(stem(a) + "_scores.csv", index=False)
    v.round(4).to_csv(stem(a) + "_differences.csv", index=False)
    p = s.pivot_table(index=["test", "city"], columns="method", values="mae")
    print(p.round(3).to_string())
    print(s[s.method == "ours"].drop(columns="method").round(3).to_string())
    print(v.round(3).to_string())


def distances(a):
    """Error and interval by distance to the nearest visible pixel, tests and gaps."""
    edges = [0, 100, 250, 500, 1000, 2000, np.inf]
    rows = []
    for test in ("area", "shape", "gap"):
        for path in sorted(glob.glob(os.path.join(a.work, f"result_{test}_*.pkl"))):
            r = pd.read_pickle(path)
            wrong = (r.truth - r.ours).abs()
            r = r.assign(wrong=wrong, inside=wrong <= r.half_width)
            place = os.path.basename(path)[len(f"result_{test}_") : -4]
            for k, t in r.groupby(pd.cut(r.distance, edges), observed=True):
                known = test != "gap"
                rows.append(
                    {
                        "test": "real gap" if test == "gap" else test,
                        "city": place,
                        "from_m": k.left,
                        "to_m": k.right,
                        "pixels": len(t),
                        "share": len(t) / len(r),
                        "mae": t.wrong.mean() if known else np.nan,
                        "coverage_90": t.inside.mean() if known else np.nan,
                        "mean_half_width": t.half_width.mean(),
                    }
                )
    d = pd.DataFrame(rows)
    d.round(4).to_csv(stem(a) + "_distances.csv", index=False)
    d["n_wrong"], d["n_in"] = d.mae * d.pixels, d.coverage_90 * d.pixels
    g = d.groupby(["test", "from_m"])[["pixels", "n_wrong", "n_in"]].sum()
    g["mae"], g["coverage"] = g.n_wrong / g.pixels, g.n_in / g.pixels
    g["share"] = g.pixels / g.groupby("test").pixels.transform("sum")
    print(g[["pixels", "share", "mae", "coverage"]].round(3).to_string())


def write_map(c, path, pixel, value):
    from affine import Affine
    from rasterio.crs import CRS

    g = np.full(c.mask.shape, np.nan, np.float32)
    g[c.row[pixel], c.col[pixel]] = value
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=g.shape[0],
        width=g.shape[1],
        count=1,
        dtype="float32",
        crs=CRS.from_wkt(c.crs),
        transform=Affine(*c.transform),
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(g, 1)
    return g


def maps(a):
    """Estimated map and uncertainty map of one city.

    A pixel with fewer than 3 dates is estimated from all others. A measured pixel
    shows the estimate of the area test, when its own 2 km block was hidden.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = time.time()
    c = City(a, a.city)
    hide = ~c.known
    folder = os.path.join(a.out_inference, a.city)
    os.makedirs(folder, exist_ok=True)
    info = {"city": a.city, "pixels": len(c.x), "gap_pixels": int(hide.sum())}
    held = pd.read_pickle(os.path.join(a.work, f"result_area_{a.city}.pkl"))
    parts = [held[["pixel", "ours", "half_width"]]]
    if hide.any():
        t1 = time.time()
        r = fill(c, elsewhere(a, a.city), hide, BLOCK_M, SEED, methods=False)
        info["seconds_gap_filling"] = round(time.time() - t1, 1)
        r["truth"] = np.nan
        r.to_pickle(os.path.join(a.work, f"result_gap_{a.city}.pkl"))
        parts.append(r[["pixel", "ours", "half_width"]])
        info["gap_median_half_width_c"] = float(r.half_width.median())
        info["gap_distance_m_median_90_max"] = [
            float(v) for v in r.distance.quantile([0.5, 0.9, 1])
        ]
    r = pd.concat(parts)
    known = np.flatnonzero(c.known)
    out = os.path.join(folder, "{}.tif")
    panels = [
        ("Measured (median of dates)", known, c.median[known], "measured_v2_c"),
        ("Estimated", r.pixel, r.ours, "estimated_v2_c"),
        ("Half width of the 90% interval", r.pixel, r.half_width, "half_width_v2_c"),
    ]
    grids = [write_map(c, out.format(n), i, v) for _, i, v, n in panels]
    r0, r1, c0, c1 = c.row.min(), c.row.max() + 1, c.col.min(), c.col.max() + 1
    lo, hi = np.nanquantile(grids[1], [0.02, 0.98])
    fig, ax = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
    outside = np.where(c.mask, np.nan, 1.0)[r0:r1, c0:c1]
    for i, g in enumerate(grids):
        ax[i].set_facecolor("#d9d8d4")
        span = (lo, hi) if i < 2 else (0, np.nanquantile(g, 0.98))
        im = ax[i].imshow(
            g[r0:r1, c0:c1],
            cmap="OrRd" if i < 2 else "Blues",
            vmin=span[0],
            vmax=span[1],
            interpolation="nearest",
        )
        ax[i].imshow(outside, cmap="Greys", vmin=1, vmax=2, interpolation="nearest")
        ax[i].set_title(panels[i][0], fontsize=11, loc="left")
        ax[i].set_xticks([])
        ax[i].set_yticks([])
        ax[i].spines[:].set_visible(False)
        fig.colorbar(im, ax=ax[i], shrink=0.6, label="°C", pad=0.01)
    fig.suptitle(
        f"{a.city.title()}: Landsat surface temperature, June to September "
        "2023-2025 (grey: fewer than 3 dates)",
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.savefig(f"{stem(a)}_map_{a.city}.png", dpi=150)
    info["seconds"] = round(time.time() - t0, 1)
    try:
        import psutil

        m = psutil.Process().memory_info()
        info["peak_memory_gb"] = round(getattr(m, "peak_wset", m.rss) / 1e9, 2)
    except ImportError:
        pass
    save_json(os.path.join(a.work, f"maps_{a.city}.json"), info)
    print(info)


STAGES = (
    stack,
    settings,
    cloud,
    cloud_ours,
    area,
    shape,
    city,
    report,
    maps,
    distances,
)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=[f.__name__ for f in STAGES])
    p.add_argument("--city", choices=CITIES)
    p.add_argument("--landsat-root")
    p.add_argument("--weather", help="hourly file, with {city} in the path")
    p.add_argument("--first-work", help="folder with {city}_features.npz")
    p.add_argument("--work", default=".")
    p.add_argument("--out-analyses", default=".")
    p.add_argument("--out-inference", default=".")
    p.add_argument("--stamp", default="YYMMDD")
    a = p.parse_args()
    globals()[a.stage](a)


if __name__ == "__main__":
    main()
