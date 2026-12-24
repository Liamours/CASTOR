"""Task 4 (air_cooling_scenarios): InVEST Urban Cooling for five cities, a
current-conditions run tested against the Bandung air temperature survey, and
one scenario per project type (street trees, depaved parking, green roofs).

Stages::

    python experiments/air_cooling_scenarios.py prepare   --city bandung ...
    python experiments/air_cooling_scenarios.py calibrate ...   # Bandung only
    python experiments/air_cooling_scenarios.py run       --city bandung ...
    python experiments/air_cooling_scenarios.py report    ...

InVEST crops every raster to the bounding box of its area of interest, so the
area given to InVEST is the whole padded grid; district means are computed here
from the kecamatan polygons. HM is an index, not a temperature; degrees C are
written for Bandung only, where the model is calibrated on the Heat Watch survey.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from castor_model.evaluation.regression import (  # noqa: E402
    compute_regression_summary,
    spearman_rank_corr,
)
from castor_model.evaluation.splits import assign_spatial_block_ids  # noqa: E402
from castor_model.geospatial.landsat import compute_landsat_albedo  # noqa: E402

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
UTM = {
    "bandung": 32748,
    "jakarta": 32748,
    "medan": 32647,
    "banjarmasin": 32750,
    "makassar": 32750,
}
CELL = 10.0
PAD = 2500.0
WC = [10, 20, 30, 40, 50, 60, 80, 90, 95]
KC = {
    10: 1.00,
    20: 0.85,
    30: 0.85,
    40: 1.20,
    50: 0.10,
    60: 0.20,
    80: 1.05,
    90: 1.10,
    95: 1.00,
}
GREEN = {
    10: 1,
    20: 1,
    30: 1,
    40: 1,
    50: 0,
    60: 0,
    80: 0,
    90: 1,
    95: 1,
    110: 1,
    120: 1,
    130: 0,
}
STREET, DEPAVE, ROOF = 110, 120, 130
KC_ROOF = 0.62
SCENARIOS = {"street_trees": STREET, "depave_parking": DEPAVE, "green_roof": ROOF}
WEIGHTS = {"cc_weight_shade": 0.6, "cc_weight_albedo": 0.2, "cc_weight_eti": 0.2}
COOL_DIST = 100.0
RADII = (250, 500, 1000, 2000)
SEED = 20261222


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------ inputs


def read_admin(boundary_zip: str, level: int, where: str):
    import geopandas as gpd

    return gpd.read_file(
        f"/vsizip/{boundary_zip}/idn_admin{level}.geojson", where=where
    )


def city_shapes(boundary_zip: str, city: str):
    names = ", ".join("'" + n + "'" for n in CITIES[city])
    adm2 = read_admin(boundary_zip, 2, f"adm2_name IN ({names})")
    codes = ", ".join("'" + c + "'" for c in adm2["adm2_pcode"])
    adm3 = read_admin(boundary_zip, 3, f"adm2_pcode IN ({codes})")
    crs = f"EPSG:{UTM[city]}"
    return adm2.to_crs(crs), adm3[
        ["adm3_pcode", "adm3_name", "adm2_name", "geometry"]
    ].to_crs(crs)


def grid_for(adm2) -> dict:
    x0, y0, x1, y1 = adm2.total_bounds
    left = np.floor((x0 - PAD) / CELL) * CELL
    top = np.ceil((y1 + PAD) / CELL) * CELL
    w = int(np.ceil((x1 + PAD - left) / CELL))
    h = int(np.ceil((top - (y0 - PAD)) / CELL))
    return {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "crs": adm2.crs,
        "transform": from_origin(left, top, CELL, CELL),
        "compress": "deflate",
        "tiled": True,
    }


def save(path: str, arr: np.ndarray, prof: dict, dtype: str, nodata) -> None:
    with rasterio.open(path, "w", **dict(prof, dtype=dtype, nodata=nodata)) as dst:
        dst.write(arr.astype(dtype), 1)


def canopy_share(canopy_dir: str, prof: dict) -> np.ndarray:
    """Share of each 10 m cell with canopy >= 2 m (block-reduced by 8 in the native grid first)."""
    out = np.full((prof["height"], prof["width"]), np.nan, np.float32)
    for p in sorted(glob.glob(os.path.join(canopy_dir, "*_chm_*.tif"))):
        with rasterio.open(p) as src:
            f = 8
            h8, w8 = src.height // f, src.width // f
            share = np.zeros((h8, w8), np.float32)
            step = 256
            for r0 in range(0, h8, step):
                r1 = min(h8, r0 + step)
                win = rasterio.windows.Window(0, r0 * f, w8 * f, (r1 - r0) * f)
                a = src.read(1, window=win)
                ind = (a >= 2).reshape(r1 - r0, f, w8, f)
                share[r0:r1] = ind.mean(axis=(1, 3))
            tr = src.transform * src.transform.scale(f, f)
            dst = np.full_like(out, np.nan)
            reproject(
                share,
                dst,
                src_transform=tr,
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=prof["transform"],
                dst_crs=prof["crs"],
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            out = np.where(np.isfinite(dst), dst, out)
    return out


def albedo_by_class(landsat_root: str, city: str, lulc: np.ndarray, prof: dict) -> dict:
    stack, ref = [], None
    for year in ("2023", "2024", "2025"):
        for d in sorted(
            glob.glob(os.path.join(landsat_root, "full", city, year, "L*"))
        ):
            s = os.path.basename(d)
            if int(s[21:23]) not in range(6, 10):
                continue
            bands = {}
            for b in ("blue", "red", "nir08", "swir16", "swir22"):
                with rasterio.open(os.path.join(d, f"{s}_{b}.tif")) as src:
                    bands[b] = src.read(1)
                    ref = src.profile if ref is None else ref
            with rasterio.open(os.path.join(d, f"{s}_qa_pixel.tif")) as src:
                qa = src.read(1)
            stack.append(compute_landsat_albedo(bands, qa).astype(np.float32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        alb = np.nanmedian(np.stack(stack), axis=0)
    out = {}
    for c in WC:
        frac = np.zeros(alb.shape, np.float32)
        reproject(
            (lulc == c).astype(np.float32),
            frac,
            src_transform=prof["transform"],
            src_crs=prof["crs"],
            dst_transform=ref["transform"],
            dst_crs=ref["crs"],
            resampling=Resampling.average,
        )
        for purity in (0.8, 0.5):
            v = alb[(frac >= purity) & np.isfinite(alb)]
            if v.size >= 50:
                out[c] = {
                    "albedo": float(np.median(v)),
                    "n_pixels": int(v.size),
                    "purity": purity,
                }
                break
    return out


def scenario_geometries(osm_pbf: str, candidates_csv: str, city: str, crs) -> dict:
    import pyogrio

    cand = pd.read_csv(candidates_csv)
    if city == "jakarta":
        cand = cand[~cand["district"].isin(["Danau Sunter", "Danau Sunter Dll"])]
    cand = cand[cand["status"] == "unverified"]
    lines = pyogrio.read_dataframe(osm_pbf, layer="lines", columns=["osm_id"])
    polys = pyogrio.read_dataframe(
        osm_pbf, layer="multipolygons", columns=["osm_id", "osm_way_id"]
    )
    out = {}
    for ptype in SCENARIOS:
        ids = cand.loc[cand["project_type"] == ptype, "osm_id"]
        ways = set(ids[ids.str[0] == "w"].str[1:])
        rels = set(ids[ids.str[0] == "r"].str[1:])
        if ptype == "street_trees":
            g = lines[lines["osm_id"].isin(ways)]
        else:
            g = polys[polys["osm_way_id"].isin(ways) | polys["osm_id"].isin(rels)]
        out[ptype] = {
            "geom": g.to_crs(crs),
            "candidates": int(len(ids)),
            "matched": int(len(g)),
        }
    return out


def prepare(args) -> None:
    city = args.city
    t0 = time.time()
    work = os.path.join(args.work, city)
    os.makedirs(work, exist_ok=True)
    adm2, adm3 = city_shapes(args.boundary_zip, city)
    prof = grid_for(adm2)
    adm3.to_file(os.path.join(work, "districts.gpkg"), driver="GPKG")
    log(f"{city}: grid {prof['height']}x{prof['width']}, {len(adm3)} districts")

    with rasterio.open(
        os.path.join(
            args.worldcover_root, "full", city, f"esa_worldcover_2021_{city}.tif"
        )
    ) as src:
        lulc = np.zeros((prof["height"], prof["width"]), np.uint8)
        reproject(
            src.read(1),
            lulc,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=0,
            dst_transform=prof["transform"],
            dst_crs=prof["crs"],
            dst_nodata=0,
            resampling=Resampling.nearest,
        )
    present = sorted(int(v) for v in np.unique(lulc) if v != 0)
    unknown = [v for v in present if v not in KC]
    if unknown:
        raise ValueError(f"WorldCover classes without parameters: {unknown}")

    share = canopy_share(os.path.join(args.canopy_root, "full", city), prof)
    shade = {c: float(np.nanmean(share[lulc == c])) for c in present}
    albedo = albedo_by_class(args.landsat_root, city, lulc, prof)
    log(f"{city}: shade and albedo per class done")

    geoms = scenario_geometries(
        os.path.join(args.osm_root, "cities", city, f"{city}_green_candidates.osm.pbf"),
        os.path.join(args.candidates_root, city, f"{city}_candidates.csv.gz"),
        city,
        prof["crs"],
    )
    save(os.path.join(work, "lulc_current.tif"), lulc, prof, "uint8", 0)
    conv = {}
    for ptype, code in SCENARIOS.items():
        g = geoms[ptype]["geom"]
        if len(g) == 0:
            target = np.zeros(lulc.shape, bool)
        else:
            target = rasterize(
                ((geom, 1) for geom in g.geometry),
                out_shape=lulc.shape,
                transform=prof["transform"],
                fill=0,
                dtype="uint8",
            ).astype(bool)
        if ptype == "green_roof":
            target &= lulc == 50
        elif ptype == "street_trees":
            target &= ~np.isin(lulc, [0, 10, 80, 95])
        else:
            target &= ~np.isin(lulc, [0, 10, 80])
        scen = np.where(target, code, lulc).astype(np.uint8)
        save(os.path.join(work, f"lulc_{ptype}.tif"), scen, prof, "uint8", 0)
        conv[ptype] = {
            "candidates": geoms[ptype]["candidates"],
            "matched_geometries": geoms[ptype]["matched"],
            "cells_converted": int(target.sum()),
            "area_ha": float(target.sum() * CELL * CELL / 1e4),
            "from_class": {
                str(int(k)): int(v)
                for k, v in zip(*np.unique(lulc[target], return_counts=True))
            },
        }
    meta = {
        "city": city,
        "grid": [prof["height"], prof["width"]],
        "crs": f"EPSG:{UTM[city]}",
        "class_cells": {str(c): int((lulc == c).sum()) for c in present},
        "shade": {str(k): v for k, v in shade.items()},
        "albedo": {str(k): v for k, v in albedo.items()},
        "conversions": conv,
        "runtime_s": round(time.time() - t0, 1),
    }
    json.dump(meta, open(os.path.join(work, "prepare_meta.json"), "w"), indent=2)
    log(
        f"{city}: prepared in {meta['runtime_s']} s; conversions {json.dumps({k: v['area_ha'] for k, v in conv.items()})}"
    )


# ------------------------------------------------------------------ tables


def pooled_albedo(work_root: str) -> dict:
    vals = {}
    for p in glob.glob(os.path.join(work_root, "*", "prepare_meta.json")):
        for k, v in json.load(open(p))["albedo"].items():
            vals.setdefault(int(k), []).append(v["albedo"])
    return {k: float(np.median(v)) for k, v in vals.items()}


def biophysical_table(
    work_root: str, city: str, kc_built: float = KC[50]
) -> pd.DataFrame:
    meta = json.load(open(os.path.join(work_root, city, "prepare_meta.json")))
    pooled = pooled_albedo(work_root)
    shade = {int(k): v for k, v in meta["shade"].items()}
    alb = {int(k): v["albedo"] for k, v in meta["albedo"].items()}
    src = {}

    def a(c):
        if c in alb:
            src[c] = "city"
            return alb[c]
        src[c] = "five-city pooled"
        return pooled[c]

    rows = []
    for c in sorted(shade):
        kc = kc_built if c == 50 else KC[c]
        rows.append(
            {
                "lucode": c,
                "shade": shade[c],
                "kc": kc,
                "albedo": a(c),
                "green_area": GREEN[c],
            }
        )
    t_shade, g_shade = shade.get(10, 0.0), shade.get(30, 0.0)
    t_alb, g_alb = a(10), a(30)
    rows.append(
        {
            "lucode": STREET,
            "shade": t_shade,
            "kc": 1.00,
            "albedo": t_alb,
            "green_area": 1,
        }
    )
    rows.append(
        {
            "lucode": DEPAVE,
            "shade": 0.5 * t_shade + 0.5 * g_shade,
            "kc": 0.925,
            "albedo": 0.5 * (t_alb + g_alb),
            "green_area": 1,
        }
    )
    rows.append(
        {"lucode": ROOF, "shade": 0.0, "kc": KC_ROOF, "albedo": g_alb, "green_area": 0}
    )
    df = pd.DataFrame(rows)
    df["albedo_source"] = df["lucode"].map(lambda c: src.get(c, "derived"))
    return df


# ------------------------------------------------------------------ InVEST


def run_invest(
    work: str,
    tag: str,
    lulc: str,
    table: pd.DataFrame,
    et0: float,
    radius: float,
    t_ref: float,
    uhi_max: float,
) -> dict:
    from natcap.invest import urban_cooling_model

    ws = os.path.join(work, "runs", tag)
    os.makedirs(ws, exist_ok=True)
    table_path = os.path.join(ws, "biophysical.csv")
    table.drop(columns=["albedo_source"], errors="ignore").to_csv(
        table_path, index=False
    )
    with rasterio.open(lulc) as src:
        prof = src.profile
        bounds = src.bounds
    # InVEST crops every raster to the AOI's bounding box. The AOI given to InVEST
    # is therefore the whole padded grid; district means are computed separately.
    extent_path = os.path.join(ws, "model_extent.gpkg")
    import geopandas as gpd
    from shapely.geometry import box

    gpd.GeoDataFrame({"id": [1]}, geometry=[box(*bounds)], crs=prof["crs"]).to_file(
        extent_path, driver="GPKG"
    )
    et0_path = os.path.join(ws, "et0.tif")
    with rasterio.open(
        et0_path, "w", **dict(prof, dtype="float32", nodata=-1.0)
    ) as dst:
        dst.write(np.full((prof["height"], prof["width"]), et0, np.float32), 1)
    args = {
        "workspace_dir": ws,
        "results_suffix": "",
        "n_workers": -1,
        "lulc_raster_path": lulc,
        "ref_eto_raster_path": et0_path,
        "aoi_vector_path": extent_path,
        "biophysical_table_path": table_path,
        "green_area_cooling_distance": COOL_DIST,
        "t_air_average_radius": float(radius),
        "t_ref": float(t_ref),
        "uhi_max": float(uhi_max),
        "do_energy_valuation": False,
        "do_productivity_valuation": False,
        "cc_method": "factors",
        **WEIGHTS,
    }
    t0 = time.time()
    urban_cooling_model.execute(args)
    return {"workspace": ws, "runtime_s": round(time.time() - t0, 1)}


def find(ws: str, stem: str) -> str:
    hits = glob.glob(os.path.join(ws, "**", f"{stem}*.tif"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{stem} not in {ws}")
    return sorted(hits, key=len)[0]


def et0_for(era5_root: str, city: str, period: str) -> float:
    path = os.path.join(era5_root, "full", f"{city}_era5_2021_2026_daily.json")
    d = json.load(open(path))["daily"]
    s = pd.Series(d["et0_fao_evapotranspiration"], index=pd.to_datetime(d["time"]))
    if period == "survey":
        return float(s.loc["2022-07-31"])
    s = s[
        (s.index.year >= 2023)
        & (s.index.year <= 2025)
        & s.index.month.isin([6, 7, 8, 9])
    ]
    return float(s.mean())


# ------------------------------------------------------------------ calibration


def calibrate(args) -> None:
    from pyproj import Transformer

    work = os.path.join(args.work, "bandung")
    table = biophysical_table(args.work, "bandung")
    et0 = et0_for(args.era5_root, "bandung", "survey")
    pix = pd.read_csv(args.survey_pixels)
    tf = Transformer.from_crs("EPSG:32648", f"EPSG:{UTM['bandung']}", always_xy=True)
    x, y = tf.transform(pix["x"].to_numpy(), pix["y"].to_numpy())
    blocks = assign_spatial_block_ids(pix["x"].to_numpy(), pix["y"].to_numpy(), 1000.0)
    ub = np.unique(blocks)
    meas = pix["air_temp_c"].to_numpy()
    outputs = {}
    for r in RADII:
        info = run_invest(
            work,
            f"calib_r{r}",
            os.path.join(work, "lulc_current.tif"),
            table,
            et0,
            r,
            0.0,
            1.0,
        )
        with rasterio.open(find(info["workspace"], "T_air")) as src:
            outputs[r] = np.array([v[0] for v in src.sample(zip(x, y))], dtype=float)
        log(f"calibration run r={r} m: {info['runtime_s']} s")

    def fit(sel, r):
        A = np.column_stack([np.ones(sel.sum()), outputs[r][sel]])
        coef, *_ = np.linalg.lstsq(A, meas[sel], rcond=None)
        return coef

    def split(seed):
        rng = np.random.default_rng(seed)
        cal_blocks = rng.permutation(ub)[: ub.size // 2]
        return np.isin(blocks, cal_blocks)

    def evaluate(seed):
        cal = split(seed)
        r2 = {}
        for r in RADII:
            t_ref, uhi = fit(cal, r)
            pred = t_ref + uhi * outputs[r][cal]
            r2[r] = (
                compute_regression_summary(meas[cal], pred)["r2"]
                if uhi > 0
                else -np.inf
            )
        best = max(r2, key=r2.get)
        t_ref, uhi = fit(cal, best)
        test = ~cal
        pred = t_ref + uhi * outputs[best][test]
        sc = compute_regression_summary(meas[test], pred)
        sc["spearman"] = spearman_rank_corr(meas[test], pred)
        null = compute_regression_summary(
            meas[test], np.full(test.sum(), meas[cal].mean())
        )
        return {
            "seed": seed,
            "radius_m": best,
            "t_ref": float(t_ref),
            "uhi_max": float(uhi),
            "cal_r2_by_radius": {str(k): float(v) for k, v in r2.items()},
            "n_cal_pixels": int(cal.sum()),
            "n_test_pixels": int(test.sum()),
            "test": sc,
            "test_null_rmse": null["rmse_c"],
        }

    main = evaluate(SEED)
    cal = split(SEED)
    best = main["radius_m"]
    pd.DataFrame(
        {
            "x_32648": pix["x"],
            "y_32648": pix["y"],
            "block": blocks,
            "half": np.where(cal, "calibration", "test"),
            "measured_air_temp_c": meas,
            "invest_output": outputs[best],
            "predicted_air_temp_c": main["t_ref"] + main["uhi_max"] * outputs[best],
        }
    ).to_csv(
        os.path.join(
            args.out_analyses,
            f"air_cooling_scenarios-{args.stamp}_calibration_pixels.csv",
        ),
        index=False,
        float_format="%.4f",
    )
    reps = [evaluate(SEED + k) for k in range(1, 101)]
    rep = pd.DataFrame(
        [
            {
                "seed": r["seed"],
                "radius_m": r["radius_m"],
                "t_ref": r["t_ref"],
                "uhi_max": r["uhi_max"],
                **{f"test_{k}": v for k, v in r["test"].items()},
                "test_null_rmse": r["test_null_rmse"],
            }
            for r in reps
        ]
    )
    stem = os.path.join(args.out_analyses, f"air_cooling_scenarios-{args.stamp}")
    rep.to_csv(f"{stem}_calibration_splits.csv", index=False, float_format="%.4f")
    out = {
        "main_split": main,
        "et0_mm": et0,
        "n_pixels": int(len(pix)),
        "n_blocks": int(ub.size),
        "spread_100_splits": {
            c: [float(rep[c].quantile(q)) for q in (0.05, 0.5, 0.95)]
            for c in [
                "test_rmse_c",
                "test_r2",
                "test_spearman",
                "test_null_rmse",
                "uhi_max",
                "t_ref",
            ]
        },
        "radius_choice_counts": rep["radius_m"].value_counts().to_dict(),
    }
    json.dump(out, open(f"{stem}_calibration.json", "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


# ------------------------------------------------------------------ scenarios


def zonal(work: str, raster: str) -> pd.DataFrame:
    import geopandas as gpd

    d = gpd.read_file(os.path.join(work, "districts.gpkg"))
    with rasterio.open(raster) as src:
        a = src.read(1).astype(float)
        nod = src.nodata
        if nod is not None:
            a[a == nod] = np.nan
        lab = rasterize(
            ((g, i + 1) for i, g in enumerate(d.geometry)),
            out_shape=a.shape,
            transform=src.transform,
            fill=0,
            dtype="int32",
        )
    rows = []
    for i, r in d.iterrows():
        m = (lab == i + 1) & np.isfinite(a)
        rows.append(
            {
                "adm3_pcode": r["adm3_pcode"],
                "district": r["adm3_name"],
                "cells": int(m.sum()),
                "mean": float(a[m].mean()) if m.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_city(args) -> None:
    city = args.city
    work = os.path.join(args.work, city)
    calib = json.load(
        open(
            os.path.join(
                args.out_analyses,
                f"air_cooling_scenarios-{args.stamp}_calibration.json",
            )
        )
    )
    main = calib["main_split"]
    radius = main["radius_m"]
    t_ref, uhi = (main["t_ref"], main["uhi_max"]) if city == "bandung" else (0.0, 1.0)
    et0 = et0_for(args.era5_root, city, "season")
    outdir = os.path.join(args.out_inference, city)
    os.makedirs(outdir, exist_ok=True)
    with rasterio.open(os.path.join(work, "lulc_current.tif")) as src:
        prof = src.profile
    import geopandas as gpd

    inside = rasterize(
        ((g, 1) for g in gpd.read_file(os.path.join(work, "districts.gpkg")).geometry),
        out_shape=(prof["height"], prof["width"]),
        transform=prof["transform"],
        fill=0,
        dtype="uint8",
    ).astype(bool)

    def read(path):
        with rasterio.open(path) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a[a == np.float32(src.nodata)] = np.nan
        a[~inside] = np.nan
        return a

    base_maps = {}
    variants = [("current", KC[50])] + [(p, KC[50]) for p in SCENARIOS]
    if city == "bandung":
        variants += [(v, k) for k in (0.0, 0.3) for v in ["current", *SCENARIOS]]
    rows, timing = [], {}
    for name, kc_b in variants:
        tag = name if kc_b == KC[50] else f"{name}_kcbuilt{kc_b:g}"
        lulc = os.path.join(
            work, "lulc_current.tif" if name == "current" else f"lulc_{name}.tif"
        )
        info = run_invest(
            work,
            tag,
            lulc,
            biophysical_table(args.work, city, kc_b),
            et0,
            radius,
            t_ref,
            uhi,
        )
        timing[tag] = info["runtime_s"]
        hm = zonal(work, find(info["workspace"], "hm"))
        ta = zonal(work, find(info["workspace"], "T_air"))
        hm = hm.rename(columns={"mean": "hm_mean"})
        hm["t_air_mean"] = ta["mean"]
        hm["run"] = tag
        rows.append(hm)
        if kc_b == KC[50]:
            base_maps[name] = (
                read(find(info["workspace"], "hm")),
                read(find(info["workspace"], "T_air")),
            )
        log(f"{city} {tag}: {info['runtime_s']} s")
    hm0, ta0 = base_maps["current"]
    save(os.path.join(outdir, "hm_current.tif"), hm0, prof, "float32", np.nan)
    if city == "bandung":
        save(
            os.path.join(outdir, "air_temp_current_c.tif"), ta0, prof, "float32", np.nan
        )
    for p in SCENARIOS:
        hm1, ta1 = base_maps[p]
        save(
            os.path.join(outdir, f"hm_change_{p}.tif"),
            hm1 - hm0,
            prof,
            "float32",
            np.nan,
        )
        if city == "bandung":
            save(
                os.path.join(outdir, f"air_temp_change_{p}_c.tif"),
                ta1 - ta0,
                prof,
                "float32",
                np.nan,
            )
    df = pd.concat(rows, ignore_index=True)
    df["city"] = city
    df.to_csv(os.path.join(work, "district_results.csv"), index=False)
    json.dump(
        {
            "radius_m": radius,
            "t_ref": t_ref,
            "uhi_max": uhi,
            "et0_mm": et0,
            "runtime_s": timing,
        },
        open(os.path.join(work, "run_meta.json"), "w"),
        indent=2,
    )


def report(args) -> None:
    stem = os.path.join(args.out_analyses, f"air_cooling_scenarios-{args.stamp}")
    tables, dist, conv = [], [], []
    for city in CITIES:
        work = os.path.join(args.work, city)
        t = biophysical_table(args.work, city)
        t.insert(0, "city", city)
        tables.append(t)
        meta = json.load(open(os.path.join(work, "prepare_meta.json")))
        for p, c in meta["conversions"].items():
            conv.append(
                {
                    "city": city,
                    "project_type": p,
                    **{k: v for k, v in c.items() if k != "from_class"},
                }
            )
        df = pd.read_csv(os.path.join(work, "district_results.csv"))
        base = df[df["run"] == "current"].set_index("adm3_pcode")
        for p in SCENARIOS:
            s = df[df["run"] == p].set_index("adm3_pcode")
            out = base[["district", "cells", "hm_mean"]].copy()
            out["city"] = city
            out["project_type"] = p
            out["hm_scenario"] = s["hm_mean"]
            out["hm_change"] = s["hm_mean"] - base["hm_mean"]
            if city == "bandung":
                out["t_air_current_c"] = base["t_air_mean"]
                out["t_air_change_c"] = s["t_air_mean"] - base["t_air_mean"]
            dist.append(out.reset_index())
        if city == "bandung":
            sens = []
            for kc in (0.0, 0.1, 0.3):
                suf = "" if kc == 0.1 else f"_kcbuilt{kc:g}"
                b = df[df["run"] == f"current{suf}"].set_index("adm3_pcode")
                for p in SCENARIOS:
                    s = df[df["run"] == f"{p}{suf}"].set_index("adm3_pcode")
                    w = b["cells"]
                    sens.append(
                        {
                            "kc_built_up": kc,
                            "project_type": p,
                            "city_mean_t_air_change_c": float(
                                ((s["t_air_mean"] - b["t_air_mean"]) * w).sum()
                                / w.sum()
                            ),
                            "city_mean_hm_change": float(
                                ((s["hm_mean"] - b["hm_mean"]) * w).sum() / w.sum()
                            ),
                        }
                    )
            pd.DataFrame(sens).to_csv(
                f"{stem}_kc_sensitivity_bandung.csv", index=False, float_format="%.5f"
            )
    pd.concat(tables).to_csv(
        f"{stem}_biophysical_tables.csv", index=False, float_format="%.4f"
    )
    pd.DataFrame(conv).to_csv(
        f"{stem}_conversions.csv", index=False, float_format="%.2f"
    )
    d = pd.concat(dist, ignore_index=True)
    lead = ["city", "project_type", "adm3_pcode", "district", "cells"]
    d = d[lead + [c for c in d.columns if c not in lead]]
    d.to_csv(f"{stem}_districts.csv", index=False, float_format="%.5f")
    city_rows = []
    for (city, p), g in d.groupby(["city", "project_type"]):
        w = g["cells"]
        r = {
            "city": city,
            "project_type": p,
            "hm_change_city_mean": float((g["hm_change"] * w).sum() / w.sum()),
            "hm_change_max_district": float(g["hm_change"].max()),
            "district_with_max": g.loc[g["hm_change"].idxmax(), "district"],
        }
        if city == "bandung":
            r["t_air_change_city_mean_c"] = float(
                (g["t_air_change_c"] * w).sum() / w.sum()
            )
            r["t_air_change_min_district_c"] = float(g["t_air_change_c"].min())
        city_rows.append(r)
    pd.DataFrame(city_rows).to_csv(
        f"{stem}_city_summary.csv", index=False, float_format="%.5f"
    )
    print(pd.DataFrame(city_rows).to_string())
    print(pd.DataFrame(conv).to_string())
    figures(args, stem)


TEXT, MUTED = "#191919", "#666666"
BLUE = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
LABELS = {
    "street_trees": "Street trees",
    "depave_parking": "Depaved parking",
    "green_roof": "Green roofs",
}


def figures(args, stem: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    blue = LinearSegmentedColormap.from_list("blue", BLUE)
    blue.set_bad("white")

    def read(path):
        with rasterio.open(path) as src:
            return src.read(1)

    # HM now and change per scenario, one figure per city
    for city in CITIES:
        d = os.path.join(args.out_inference, city)
        hm0 = read(os.path.join(d, "hm_current.tif"))
        rows, cols = np.where(np.isfinite(hm0))
        sl = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), dpi=110)
        im = axes[0].imshow(hm0[sl], cmap=blue, vmin=0, vmax=0.6)
        axes[0].set_title(
            "Heat mitigation index now", fontsize=9, loc="left", color=TEXT
        )
        cb = fig.colorbar(im, ax=axes[0], shrink=0.7)
        cb.set_label("HM (0-1, higher = cooler)", fontsize=8, color=MUTED)
        changes = [read(os.path.join(d, f"hm_change_{p}.tif"))[sl] for p in SCENARIOS]
        top = max(
            float(np.nanpercentile(c[c > 0], 99)) if (c > 0).any() else 0.01
            for c in changes
        )
        for ax, p, ch in zip(axes[1:], SCENARIOS, changes):
            im = ax.imshow(np.where(ch > 0, ch, np.nan), cmap=blue, vmin=0, vmax=top)
            ax.imshow(
                np.where(np.isfinite(ch) & ~(ch > 0), 1.0, np.nan),
                cmap=LinearSegmentedColormap.from_list("g", ["#ececec", "#ececec"]),
                vmin=0,
                vmax=1,
            )
            ax.set_title(
                f"{LABELS[p]}: change in HM", fontsize=9, loc="left", color=TEXT
            )
        cb = fig.colorbar(im, ax=axes[1:].tolist(), shrink=0.7)
        cb.set_label("Increase in HM (grey = no change)", fontsize=8, color=MUTED)
        for ax in axes:
            ax.set_axis_off()
        fig.suptitle(
            f"{city.capitalize()}: InVEST heat mitigation index (model output, not measured)",
            x=0.01,
            ha="left",
            fontsize=11,
            color=TEXT,
        )
        fig.savefig(f"{stem}_map_{city}.png", bbox_inches="tight")
        plt.close(fig)

    # Bandung in degrees C (calibrated, after air mixing)
    d = os.path.join(args.out_inference, "bandung")
    ta0 = read(os.path.join(d, "air_temp_current_c.tif"))
    rows, cols = np.where(np.isfinite(ta0))
    sl = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=110)
    im = axes[0].imshow(
        ta0[sl],
        cmap=blue,
        vmin=float(np.nanpercentile(ta0, 1)),
        vmax=float(np.nanpercentile(ta0, 99)),
    )
    axes[0].set_title("Air temperature now (model)", fontsize=9, loc="left", color=TEXT)
    cb = fig.colorbar(im, ax=axes[0], shrink=0.7)
    cb.set_label("°C, afternoon, calibrated", fontsize=8, color=MUTED)
    cool = [-read(os.path.join(d, f"air_temp_change_{p}_c.tif"))[sl] for p in SCENARIOS]
    top = max(float(np.nanpercentile(c, 99.5)) for c in cool)
    for ax, p, c in zip(axes[1:], SCENARIOS, cool):
        im = ax.imshow(c, cmap=blue, vmin=0, vmax=top)
        ax.set_title(f"{LABELS[p]}: cooling", fontsize=9, loc="left", color=TEXT)
    cb = fig.colorbar(im, ax=axes[1:].tolist(), shrink=0.7)
    cb.set_label("Drop in air temperature (°C)", fontsize=8, color=MUTED)
    for ax in axes:
        ax.set_axis_off()
    fig.suptitle(
        "Bandung: InVEST air temperature, calibrated on the 31 Jul 2022 afternoon "
        "survey (model output, weak test score)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.savefig(f"{stem}_map_bandung_air_temp.png", bbox_inches="tight")
    plt.close(fig)

    # Bandung calibration: measured vs modelled air temperature, test half only
    cp = pd.read_csv(f"{stem}_calibration_pixels.csv")
    test = cp[cp["half"] == "test"]
    fig, ax = plt.subplots(figsize=(5.2, 5), dpi=120)
    ax.scatter(
        test["predicted_air_temp_c"],
        test["measured_air_temp_c"],
        s=8,
        color="#257de0",
        alpha=0.35,
        linewidths=0,
    )
    lo = float(
        min(test["predicted_air_temp_c"].min(), test["measured_air_temp_c"].min())
    )
    hi = float(
        max(test["predicted_air_temp_c"].max(), test["measured_air_temp_c"].max())
    )
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
    ax.text(hi, hi, " 1:1", color=MUTED, fontsize=8, va="bottom", ha="right")
    ax.set_xlabel("InVEST air temperature, calibrated (°C)", fontsize=9, color=TEXT)
    ax.set_ylabel(
        "Measured air temperature, Heat Watch afternoon (°C)", fontsize=9, color=TEXT
    )
    ax.set_title(
        f"Bandung test blocks only (n = {len(test):,} pixels of 30 m)",
        fontsize=9,
        loc="left",
        color=TEXT,
    )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8, colors=MUTED)
    fig.savefig(f"{stem}_calibration_scatter.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    for a in (
        "--city",
        "--boundary-zip",
        "--worldcover-root",
        "--canopy-root",
        "--landsat-root",
        "--osm-root",
        "--candidates-root",
        "--work",
    ):
        p.add_argument(a, required=True)
    c = sub.add_parser("calibrate")
    for a in ("--work", "--survey-pixels", "--era5-root", "--out-analyses", "--stamp"):
        c.add_argument(a, required=True)
    r = sub.add_parser("run")
    for a in (
        "--city",
        "--work",
        "--era5-root",
        "--out-analyses",
        "--out-inference",
        "--stamp",
    ):
        r.add_argument(a, required=True)
    q = sub.add_parser("report")
    for a in ("--work", "--out-analyses", "--out-inference", "--stamp"):
        q.add_argument(a, required=True)
    args = ap.parse_args()
    {"prepare": prepare, "calibrate": calibrate, "run": run_city, "report": report}[
        args.cmd
    ](args)


if __name__ == "__main__":
    main()
