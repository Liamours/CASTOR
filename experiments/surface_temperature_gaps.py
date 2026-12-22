"""Task 2 (surface_temperature_gaps): measured Landsat surface temperature maps
for five cities, the gaps left by clouds and by missing surface temperature
values, and a LightGBM estimate for the gaps.

Measured and estimated values are written to separate files. A measured value
is never replaced.

Stages::

    python experiments/surface_temperature_gaps.py build --city bandung ...
    python experiments/surface_temperature_gaps.py model ...

``build`` writes one ``{city}_features.npz`` per city into ``--work``;
``model`` reads them, runs the tests and writes the estimated maps.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from castor_model.evaluation.regression import (  # noqa: E402
    compute_regression_summary,
    spearman_rank_corr,
)
from castor_model.evaluation.splits import (  # noqa: E402
    assign_spatial_block_ids,
    make_spatial_group_kfold,
)
from castor_model.geospatial.landsat import mask_landsat_thermal  # noqa: E402

CITIES = {
    "bandung": ["Kota Bandung"],
    "jakarta": [
        "Kota Jakarta Barat",
        "Kota Jakarta Pusat",
        "Kota Jakarta Selatan",
        "Kota Jakarta Timur",
        "Kota Jakarta Utara",
    ],
    "medan": ["Kota Medan"],
    "banjarmasin": ["Kota Banjarmasin"],
    "makassar": ["Kota Makassar"],
}
SKIP_SCENES = {"LC08_L2SP_129057_20220920_02_T1"}
YEARS = ("2023", "2024", "2025")
MONTHS = range(6, 10)
S2_BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")
S2_KEEP_SCL = (4, 5, 6, 7)
WC_CLASSES = (10, 20, 30, 40, 50, 60, 80, 90, 95)
MIN_TARGET_DATES = 3
SEED = 20261222
LGBM_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=SEED,
    n_jobs=16,
    verbose=-1,
)
MAX_TRAIN_ROWS = 300_000


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- grids


def reference_profile(landsat_root: str, city: str) -> dict:
    for kind in ("full", "cloudy"):
        for d in sorted(glob.glob(os.path.join(landsat_root, kind, city, "*", "L*"))):
            s = os.path.basename(d)
            p = os.path.join(d, f"{s}_lwir11.tif")
            if os.path.exists(p):
                with rasterio.open(p) as src:
                    return src.profile.copy()
    raise FileNotFoundError(f"No Landsat scene for {city}")


def city_mask(boundary_zip: str, names: list[str], prof: dict):
    import geopandas as gpd

    path = f"/vsizip/{boundary_zip}/idn_admin2.geojson"
    quoted = ", ".join("'" + n.replace("'", "''") + "'" for n in names)
    gdf = gpd.read_file(path, where=f"adm2_name IN ({quoted})")
    if sorted(gdf["adm2_name"]) != sorted(names):
        raise ValueError(f"Boundary mismatch: {sorted(gdf['adm2_name'])}")
    gdf = gdf.to_crs(prof["crs"])
    mask = ~geometry_mask(
        gdf.geometry,
        out_shape=(prof["height"], prof["width"]),
        transform=prof["transform"],
    )
    return mask, gdf


def warp(
    src_arr: np.ndarray,
    src_transform,
    src_crs,
    prof: dict,
    resampling=Resampling.average,
    src_nodata=np.nan,
) -> np.ndarray:
    dst = np.full((prof["height"], prof["width"]), np.nan, dtype=np.float32)
    reproject(
        source=src_arr.astype(np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=src_nodata,
        dst_transform=prof["transform"],
        dst_crs=prof["crs"],
        dst_nodata=np.nan,
        resampling=resampling,
    )
    return dst


def nanmedian_stack(stack: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    arr = np.stack(stack)
    count = np.isfinite(arr).sum(axis=0).astype(np.int16)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(arr, axis=0).astype(np.float32)
    return med, count


# ---------------------------------------------------------------- measured


def measured_maps(landsat_root: str, city: str, prof: dict) -> dict:
    stacks = {"full": [], "cloudy": []}
    scenes = {"full": [], "cloudy": []}
    for kind in ("full", "cloudy"):
        for year in YEARS:
            for d in sorted(
                glob.glob(os.path.join(landsat_root, kind, city, year, "L*"))
            ):
                s = os.path.basename(d)
                if s in SKIP_SCENES or int(s[21:23]) not in MONTHS:
                    continue
                lw = os.path.join(d, f"{s}_lwir11.tif")
                qa = os.path.join(d, f"{s}_qa_pixel.tif")
                if not (os.path.exists(lw) and os.path.exists(qa)):
                    log(f"  skip {s}: missing file")
                    continue
                with rasterio.open(lw) as a, rasterio.open(qa) as b:
                    if (
                        a.shape != (prof["height"], prof["width"])
                        or a.transform != prof["transform"]
                    ):
                        raise ValueError(f"{s} is not on the city grid")
                    _, lst = mask_landsat_thermal(a.read(1), b.read(1), nodata=0)
                stacks[kind].append(lst.astype(np.float32))
                scenes[kind].append(s)
    med_full, n_full = nanmedian_stack(stacks["full"])
    med_all, n_all = nanmedian_stack(stacks["full"] + stacks["cloudy"])
    return {
        "measured_full": med_full,
        "dates_full": n_full,
        "measured_all": med_all,
        "dates_all": n_all,
        "scenes_full": scenes["full"],
        "scenes_cloudy": scenes["cloudy"],
    }


# ---------------------------------------------------------------- features


def s2_scene_key(name: str):
    m = re.match(r"S2[ABC]_MSIL2A_(\d{8})T\d{6}_R\d{3}_T(\w{5})_(\d{8}T\d{6})$", name)
    if m:
        date, tile, proc = m.groups()
        offset = 1000 if date >= "20220125" else 0
        return (date, tile), proc, offset
    m = re.match(r"S2[ABC]_(\w{5})_(\d{8})_(\d+)_L2A$", name)
    if m:
        tile, date, ver = m.groups()
        return (date, tile), f"{int(ver):04d}", 0
    raise ValueError(f"Unknown Sentinel-2 item name: {name}")


def s2_complete(d: str) -> bool:
    name = os.path.basename(d)
    return all(
        os.path.exists(os.path.join(d, f"{name}_{b}.tif")) for b in S2_BANDS + ("SCL",)
    )


def sentinel2_features(
    s2_root: str, city: str, prof: dict
) -> tuple[dict, list[str], list[str]]:
    versions: dict = {}
    for year in YEARS:
        for d in glob.glob(os.path.join(s2_root, "full", city, year, "S2*")):
            if not os.path.isdir(d):
                continue
            key, proc, offset = s2_scene_key(os.path.basename(d))
            versions.setdefault(key, []).append((proc, d, offset))
    stacks = {b: [] for b in S2_BANDS}
    used, skipped = [], []
    for key in sorted(versions):
        # Latest complete processing of each (date, tile); incomplete ones are logged.
        cands = sorted(versions[key], reverse=True)
        complete = [c for c in cands if s2_complete(c[1])]
        skipped += [os.path.basename(c[1]) for c in cands if not s2_complete(c[1])]
        if not complete:
            log(f"  skip {key}: no complete item")
            continue
        _, d, offset = complete[0]
        name = os.path.basename(d)
        scl_path = os.path.join(d, f"{name}_SCL.tif")
        with rasterio.open(scl_path) as s:
            scl = s.read(1)
            scl_t, scl_crs = s.transform, s.crs
        for b in S2_BANDS:
            p = os.path.join(d, f"{name}_{b}.tif")
            with rasterio.open(p) as src:
                dn = src.read(1).astype(np.float32)
                tr, crs = src.transform, src.crs
                shape = dn.shape
            scl_b = np.zeros(shape, dtype=np.uint8)
            reproject(
                source=scl,
                destination=scl_b,
                src_transform=scl_t,
                src_crs=scl_crs,
                dst_transform=tr,
                dst_crs=crs,
                resampling=Resampling.nearest,
            )
            refl = (dn - offset) / 10000.0
            bad = (dn == 0) | ~np.isin(scl_b, S2_KEEP_SCL)
            refl[bad] = np.nan
            stacks[b].append(warp(refl, tr, crs, prof))
        used.append(name)
    feats = {}
    for b in S2_BANDS:
        feats[f"s2_{b}"], _ = nanmedian_stack(stacks[b])
    with np.errstate(all="ignore"):
        b3, b4, b8, b11 = (feats[f"s2_{x}"] for x in ("B03", "B04", "B08", "B11"))
        feats["ndvi"] = (b8 - b4) / (b8 + b4)
        feats["ndbi"] = (b11 - b8) / (b11 + b8)
        feats["mndwi"] = (b3 - b11) / (b3 + b11)
    return feats, used, skipped


def sentinel1_features(s1_root: str, city: str, prof: dict) -> tuple[dict, list[str]]:
    stacks = {"vv": [], "vh": []}
    used = []
    for year in YEARS:
        for p in sorted(
            glob.glob(os.path.join(s1_root, "full", city, year, "*_rtc_vv.tif"))
        ):
            for pol in ("vv", "vh"):
                path = p[: -len("vv.tif")] + f"{pol}.tif"
                with rasterio.open(path) as src:
                    a = src.read(1).astype(np.float32)
                    nod = src.nodata
                    if nod is not None:
                        a[a == nod] = np.nan
                    a[a <= 0] = np.nan
                    stacks[pol].append(warp(a, src.transform, src.crs, prof))
            used.append(os.path.basename(p)[: -len("_vv.tif")])
    feats = {}
    for pol in ("vv", "vh"):
        med, _ = nanmedian_stack(stacks[pol])
        with np.errstate(all="ignore"):
            feats[f"s1_{pol}_db"] = 10.0 * np.log10(med)
    feats["s1_vv_minus_vh_db"] = feats["s1_vv_db"] - feats["s1_vh_db"]
    return feats, used


def worldcover_features(path: str, prof: dict) -> dict:
    with rasterio.open(path) as src:
        wc = src.read(1)
        tr, crs = src.transform, src.crs
    valid = wc > 0
    feats = {}
    for c in WC_CLASSES:
        ind = np.where(valid, (wc == c).astype(np.float32), np.nan)
        feats[f"wc_{c}"] = warp(ind, tr, crs, prof)
    return feats


def dem_feature(path: str, prof: dict) -> dict:
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.float32)
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
        return {
            "elevation_m": warp(a, src.transform, src.crs, prof, Resampling.bilinear)
        }


def building_features(path: str, prof: dict) -> dict:
    with rasterio.open(path) as src:
        count = src.read(1).astype(np.float32)
        height = src.read(2).astype(np.float32)
        presence = src.read(3).astype(np.float32)
        nod = src.nodata
        tr, crs = src.transform, src.crs
    if nod is not None:
        for a in (count, height, presence):
            a[a == nod] = np.nan
    pres = warp(presence, tr, crs, prof)
    hp = warp(height * presence, tr, crs, prof)
    with np.errstate(all="ignore"):
        mean_h = np.where(pres > 0.01, hp / pres, 0.0).astype(np.float32)
    mean_h[~np.isfinite(pres)] = np.nan
    return {
        "bld_presence": pres,
        "bld_count": warp(count, tr, crs, prof),
        "bld_height_m": mean_h,
    }


def nan_mean_filter(a: np.ndarray, size: int) -> np.ndarray:
    ok = np.isfinite(a)
    num = uniform_filter(
        np.where(ok, a, 0.0).astype(np.float64), size=size, mode="constant"
    )
    den = uniform_filter(ok.astype(np.float64), size=size, mode="constant")
    with np.errstate(all="ignore"):
        out = np.where(den > 0, num / den, np.nan)
    return out.astype(np.float32)


def build_city(args) -> None:
    city = args.city
    t0 = time.time()
    prof = reference_profile(args.landsat_root, city)
    mask, _ = city_mask(args.boundary_zip, CITIES[city], prof)
    log(f"{city}: grid {prof['height']}x{prof['width']}, city pixels {int(mask.sum())}")
    meas = measured_maps(args.landsat_root, city, prof)
    log(
        f"{city}: measured from {len(meas['scenes_full'])} full + {len(meas['scenes_cloudy'])} cloudy scenes"
    )
    feats = {}
    s2, s2_used, s2_skipped = sentinel2_features(args.s2_root, city, prof)
    feats.update(s2)
    log(
        f"{city}: Sentinel-2 from {len(s2_used)} items ({len(s2_skipped)} incomplete items skipped)"
    )
    s1, s1_used = sentinel1_features(args.s1_root, city, prof)
    feats.update(s1)
    log(f"{city}: Sentinel-1 from {len(s1_used)} scenes")
    feats.update(
        worldcover_features(
            os.path.join(
                args.worldcover_root, "full", city, f"esa_worldcover_2021_{city}.tif"
            ),
            prof,
        )
    )
    feats.update(
        dem_feature(
            os.path.join(args.dem_root, "full", city, f"cop_dem_glo30_{city}.tif"), prof
        )
    )
    feats.update(
        building_features(
            os.path.join(
                args.buildings_root, "full", city, f"open_buildings_2023_{city}_4m.tif"
            ),
            prof,
        )
    )
    for size, tag in ((5, "150m"), (15, "450m")):
        feats[f"ndvi_mean_{tag}"] = nan_mean_filter(feats["ndvi"], size)
        feats[f"built_mean_{tag}"] = nan_mean_filter(feats["wc_50"], size)
    names = sorted(feats)
    os.makedirs(args.work, exist_ok=True)
    np.savez_compressed(
        os.path.join(args.work, f"{city}_features.npz"),
        X=np.stack([feats[n] for n in names]).astype(np.float32),
        names=np.array(names),
        mask=mask,
        measured_full=meas["measured_full"],
        dates_full=meas["dates_full"],
        measured_all=meas["measured_all"],
        dates_all=meas["dates_all"],
        transform=np.array(tuple(prof["transform"])[:6]),
        crs=np.array(prof["crs"].to_wkt()),
    )
    meta = {
        "city": city,
        "grid": [prof["height"], prof["width"]],
        "crs": prof["crs"].to_string(),
        "city_pixels": int(mask.sum()),
        "scenes_full": meas["scenes_full"],
        "scenes_cloudy": meas["scenes_cloudy"],
        "sentinel2_items": s2_used,
        "sentinel2_incomplete_skipped": s2_skipped,
        "sentinel1_scenes": s1_used,
        "runtime_s": round(time.time() - t0, 1),
    }
    json.dump(meta, open(os.path.join(args.work, f"{city}_meta.json"), "w"), indent=2)
    log(f"{city}: done in {meta['runtime_s']} s")


# ---------------------------------------------------------------- model


def load_city(work: str, city: str) -> dict:
    z = np.load(os.path.join(work, f"{city}_features.npz"), allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.load(open(os.path.join(work, f"{city}_meta.json")))
    return d


def city_table(d: dict, city_idx: int, block_m: float) -> pd.DataFrame:
    mask = d["mask"]
    rows, cols = np.nonzero(mask)
    t = d["transform"]
    x = t[2] + (cols + 0.5) * t[0]
    y = t[5] + (rows + 0.5) * t[4]
    df = pd.DataFrame({n: d["X"][i][rows, cols] for i, n in enumerate(d["names"])})
    df["row"], df["col"], df["x"], df["y"] = rows, cols, x, y
    df["target"] = d["measured_all"][rows, cols]
    df["dates_all"] = d["dates_all"][rows, cols]
    df["eligible"] = np.isfinite(df["target"]) & (df["dates_all"] >= MIN_TARGET_DATES)
    blk = assign_spatial_block_ids(x, y, block_size_m=block_m)
    df["block"] = city_idx * 10_000_000 + blk
    df["city_idx"] = city_idx
    return df


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats: list[str], seed: int):
    import lightgbm as lgb

    if len(train) > MAX_TRAIN_ROWS:
        train = train.sample(MAX_TRAIN_ROWS, random_state=seed)
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(train[feats], train["target"])
    return model, model.predict(test[feats])


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    out = compute_regression_summary(y, p)
    out["spearman"] = spearman_rank_corr(y, p)
    out["n_pixels"] = int(y.size)
    return out


def write_tif(path: str, arr: np.ndarray, d: dict, dtype: str, nodata) -> None:
    from affine import Affine
    from rasterio.crs import CRS

    t = d["transform"]
    prof = {
        "driver": "GTiff",
        "height": arr.shape[0],
        "width": arr.shape[1],
        "count": 1,
        "dtype": dtype,
        "crs": CRS.from_wkt(str(d["crs"])),
        "transform": Affine(*t),
        "nodata": nodata,
        "compress": "deflate",
    }
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(dtype), 1)


def candidate_coverage(root: str, city: str, d: dict, est: np.ndarray) -> dict:
    from pyproj import CRS, Transformer

    df = pd.read_csv(os.path.join(root, city, f"{city}_candidates.csv.gz"))
    n_raw = len(df)
    if city == "jakarta":
        df = df[~df["district"].isin(["Danau Sunter", "Danau Sunter Dll"])]
    tf = Transformer.from_crs("EPSG:4326", CRS.from_wkt(str(d["crs"])), always_xy=True)
    x, y = tf.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    t = d["transform"]
    col = np.floor((x - t[2]) / t[0]).astype(int)
    row = np.floor((y - t[5]) / t[4]).astype(int)
    h, w = d["mask"].shape
    ok = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    r, c = np.clip(row, 0, h - 1), np.clip(col, 0, w - 1)
    full = ok & np.isfinite(d["measured_full"][r, c])
    allm = ok & np.isfinite(d["measured_all"][r, c])
    esti = ok & np.isfinite(est[r, c])
    unver = (df["status"] == "unverified").to_numpy()
    return {
        "city": city,
        "candidates": int(len(df)),
        "rows_dropped_lakes": int(n_raw - len(df)),
        "team_file_has_value": int(df["surface_temp_median_c"].notna().sum()),
        "measured_full_only": int(full.sum()),
        "measured_full_plus_cloudy": int(allm.sum()),
        "estimate_only": int((esti & ~allm).sum()),
        "no_value": int((~allm & ~esti).sum()),
        "unverified_candidates": int(unver.sum()),
        "unverified_measured_full_plus_cloudy": int((allm & unver).sum()),
        "unverified_estimate_only": int((esti & ~allm & unver).sum()),
    }


def maps_figure(path: str, city: str, d: dict, est: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap

    orange = LinearSegmentedColormap.from_list(
        "orange", ["#fde9dc", "#f8a77a", "#f47230", "#b94a12", "#6e2a08"]
    )
    mask = d["mask"]
    meas = np.where(mask, d["measured_all"], np.nan)
    estm = np.where(mask, est, np.nan)
    gaps = np.where(mask, (d["dates_all"] == 0).astype(float), np.nan)
    both = np.concatenate([meas[np.isfinite(meas)], estm[np.isfinite(estm)]])
    vmin, vmax = np.percentile(both, [2, 98])
    rows, cols = np.nonzero(mask)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), dpi=140)
    im = axes[0].imshow(
        meas[r0:r1, c0:c1], cmap=orange, vmin=vmin, vmax=vmax, interpolation="nearest"
    )
    axes[0].set_title(
        "Measured median (Landsat, full + cloudy)",
        fontsize=9,
        loc="left",
        color="#191919",
    )
    axes[1].imshow(
        estm[r0:r1, c0:c1], cmap=orange, vmin=vmin, vmax=vmax, interpolation="nearest"
    )
    axes[1].set_title(
        "Estimated (LightGBM, every pixel)", fontsize=9, loc="left", color="#191919"
    )
    axes[2].imshow(
        gaps[r0:r1, c0:c1],
        cmap=ListedColormap(["#e6e6e6", "#1b64be"]),
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    axes[2].set_title(
        "Gap: no valid date (blue)", fontsize=9, loc="left", color="#191919"
    )
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes[:2], shrink=0.8, location="bottom", pad=0.04)
    cb.set_label(
        "Surface temperature, median June-September 2023-2025, ~10:00 local time (°C)",
        fontsize=8,
        color="#666666",
    )
    fig.suptitle(
        f"{city.capitalize()}: measured and estimated surface temperature",
        fontsize=10.5,
        x=0.01,
        ha="left",
        color="#191919",
    )
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_model(args) -> None:
    import lightgbm as lgb

    t0 = time.time()
    cities = list(CITIES)
    data = {c: load_city(args.work, c) for c in cities}
    feats = [str(n) for n in data[cities[0]]["names"]]
    tables = {c: city_table(data[c], i, args.block_m) for i, c in enumerate(cities)}
    allt = pd.concat(tables.values(), ignore_index=True)
    elig = allt[allt["eligible"]].reset_index(drop=True)
    log(f"eligible pixels: {len(elig)} of {len(allt)}")

    # Spatial block test (pooled cities)
    folds = make_spatial_group_kfold(elig["block"].to_numpy(), n_splits=5)
    oof = np.full(len(elig), np.nan)
    for k, (tr, va) in enumerate(folds):
        _, p = fit_predict(elig.iloc[tr], elig.iloc[va], feats, SEED + k)
        oof[va] = p
        log(f"spatial fold {k}: {len(va)} held-out pixels")
    rows = []
    has_s2 = np.isfinite(elig["ndvi"].to_numpy())

    def add_rows(test: str, city: str, sel: np.ndarray, pred: np.ndarray) -> None:
        y = elig["target"].to_numpy()
        for subset, m in (
            ("all", sel),
            ("with_sentinel2", sel & has_s2),
            ("without_sentinel2", sel & ~has_s2),
        ):
            if m.sum() < 30:
                continue
            r = metrics(y[m], pred[m])
            r.update({"test": test, "city": city, "subset": subset})
            rows.append(r)

    for i, c in enumerate(cities):
        add_rows("spatial_2km_blocks", c, elig["city_idx"].to_numpy() == i, oof)
    # Whole-city test
    loco = np.full(len(elig), np.nan)
    for i, c in enumerate(cities):
        sel = elig["city_idx"].to_numpy() == i
        _, p = fit_predict(elig[~sel], elig[sel], feats, SEED + 100 + i)
        loco[sel] = p
        add_rows("whole_city_left_out", c, sel, loco)
        log(f"whole-city {c}: done")
    err = pd.DataFrame(rows)
    lead = ["test", "city", "subset", "n_pixels"]
    err = err[lead + [c for c in err.columns if c not in lead]]
    stem = os.path.join(args.out_analyses, f"surface_temperature_gaps-{args.stamp}")
    err.to_csv(f"{stem}_errors.csv", index=False, float_format="%.4f")
    print(err.to_string())

    # Final model and estimated maps
    model, _ = fit_predict(elig, elig.iloc[:1], feats, SEED + 999)
    imp = pd.DataFrame(
        {
            "feature": feats,
            "gain": model.booster_.feature_importance(importance_type="gain"),
        }
    ).sort_values("gain", ascending=False)
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    imp.to_csv(f"{stem}_feature_importance.csv", index=False, float_format="%.4f")

    gap_rows, cand_rows = [], []
    for i, c in enumerate(cities):
        d, tab = data[c], tables[c]
        pred = model.predict(tab[feats])
        est = np.full(d["mask"].shape, np.nan, dtype=np.float32)
        est[tab["row"], tab["col"]] = pred
        outdir = os.path.join(args.out_inference, c)
        os.makedirs(outdir, exist_ok=True)
        mask = d["mask"]
        write_tif(
            os.path.join(outdir, "measured_median_full_c.tif"),
            np.where(mask, d["measured_full"], np.nan),
            d,
            "float32",
            np.nan,
        )
        write_tif(
            os.path.join(outdir, "valid_dates_full.tif"),
            np.where(mask, d["dates_full"], -1),
            d,
            "int16",
            -1,
        )
        write_tif(
            os.path.join(outdir, "measured_median_c.tif"),
            np.where(mask, d["measured_all"], np.nan),
            d,
            "float32",
            np.nan,
        )
        write_tif(
            os.path.join(outdir, "valid_dates.tif"),
            np.where(mask, d["dates_all"], -1),
            d,
            "int16",
            -1,
        )
        write_tif(os.path.join(outdir, "estimated_c.tif"), est, d, "float32", np.nan)
        gaps = mask & (d["dates_all"] == 0)
        write_tif(
            os.path.join(outdir, "estimated_gaps_only_c.tif"),
            np.where(gaps, est, np.nan),
            d,
            "float32",
            np.nan,
        )
        both = (
            mask
            & (d["dates_full"] >= MIN_TARGET_DATES)
            & np.isfinite(d["measured_all"])
        )
        diff = (d["measured_all"] - d["measured_full"])[both]
        gap_rows.append(
            {
                "city": c,
                "city_pixels": int(mask.sum()),
                "gap_pixels_full_only": int((mask & (d["dates_full"] == 0)).sum()),
                "gap_pixels_filled_by_cloudy": int(
                    (mask & (d["dates_full"] == 0) & (d["dates_all"] > 0)).sum()
                ),
                "gap_pixels_remaining": int(gaps.sum()),
                "pixels_under_3_dates_after_cloudy": int(
                    (mask & (d["dates_all"] > 0) & (d["dates_all"] < 3)).sum()
                ),
                "median_dates_full": float(np.median(d["dates_full"][mask])),
                "median_dates_all": float(np.median(d["dates_all"][mask])),
                "cloudy_shift_mean_c": float(np.mean(diff))
                if diff.size
                else float("nan"),
                "cloudy_shift_p05_c": float(np.percentile(diff, 5))
                if diff.size
                else float("nan"),
                "cloudy_shift_p95_c": float(np.percentile(diff, 95))
                if diff.size
                else float("nan"),
                "estimate_on_gaps_mean_c": float(np.nanmean(est[gaps]))
                if gaps.any()
                else float("nan"),
                "sentinel2_share_city": float(np.isfinite(tab["ndvi"]).mean()),
                "sentinel2_share_gaps": float(
                    np.isfinite(
                        tab["ndvi"].to_numpy()[gaps[tab["row"], tab["col"]]]
                    ).mean()
                )
                if gaps.any()
                else float("nan"),
                "measured_mean_c": float(np.nanmean(d["measured_all"][mask])),
            }
        )
        if args.candidates_root:
            cand_rows.append(candidate_coverage(args.candidates_root, c, d, est))
        maps_figure(
            os.path.join(
                args.out_analyses, f"surface_temperature_gaps-{args.stamp}_map_{c}.png"
            ),
            c,
            d,
            est,
        )
    if cand_rows:
        pd.DataFrame(cand_rows).to_csv(f"{stem}_candidates_coverage.csv", index=False)
        print(pd.DataFrame(cand_rows).to_string())
    gaps_df = pd.DataFrame(gap_rows)
    gaps_df.to_csv(f"{stem}_gap_counts.csv", index=False, float_format="%.4f")
    print(gaps_df.to_string())

    run = {
        "eligible_pixels": int(len(elig)),
        "features": feats,
        "lightgbm": lgb.__version__,
        "runtime_s": round(time.time() - t0, 1),
        "city_meta": {c: data[c]["meta"] for c in cities},
    }
    json.dump(run, open(f"{stem}_run.json", "w", encoding="utf-8"), indent=2)
    log(f"model stage done in {run['runtime_s']} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--city", required=True, choices=list(CITIES))
    b.add_argument("--landsat-root", required=True)
    b.add_argument("--s2-root", required=True)
    b.add_argument("--s1-root", required=True)
    b.add_argument("--worldcover-root", required=True)
    b.add_argument("--dem-root", required=True)
    b.add_argument("--buildings-root", required=True)
    b.add_argument("--boundary-zip", required=True)
    b.add_argument("--work", required=True)
    m = sub.add_parser("model")
    m.add_argument("--work", required=True)
    m.add_argument("--out-analyses", required=True)
    m.add_argument("--out-inference", required=True)
    m.add_argument("--stamp", required=True)
    m.add_argument("--block-m", type=float, default=2000.0)
    m.add_argument(
        "--candidates-root", help="folder with {city}/{city}_candidates.csv.gz"
    )
    args = ap.parse_args()
    if args.cmd == "build":
        build_city(args)
    else:
        run_model(args)


if __name__ == "__main__":
    main()
