"""Task 1 (air_temperature_check): compare Landsat surface temperature with
Heat Watch air temperature in Kota Bandung.

Surface temperature (Landsat, ~10:00 local time) and air temperature (vehicle
sensors, 31 July 2022) are different quantities. This script only asks whether
their spatial rankings agree.

Example (paths point at the shared ``ESCAPE-UI/data`` inputs)::

    python experiments/air_temperature_check.py \
        --survey-zip .../heat_watch_bandung/traverses_chw_bandung_310822.zip \
        --boundary-zip .../hdx_cod_ab_idn/full/idn_admin_boundaries.geojson.zip \
        --landsat-root .../landsat_c2_l2 \
        --settings .../air_temperature_check-YYMMDD_settings.json \
        --out-analyses .../results/analyses \
        --out-inference .../results/inference/air_temperature_check/bandung \
        --stamp YYMMDD
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from castor_model.evaluation.regression import spearman_rank_corr  # noqa: E402
from castor_model.evaluation.splits import assign_spatial_block_ids  # noqa: E402
from castor_model.geospatial.landsat import mask_landsat_thermal  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SCENE_2022 = "LC08_L2SP_122065_20220802_02_T1"
MEDIAN_YEARS = ("2023", "2024", "2025")
MEDIAN_MONTHS = range(6, 10)
PERIODS = ("af", "am", "pm")
PERIOD_LABEL = {
    "af": "afternoon (main)",
    "am": "morning",
    "pm": "evening",
}

# Single-hue ramps: orange for surface temperature, blue for air temperature,
# so the two quantities are never shown on the same colour scale.
ORANGE = LinearSegmentedColormap.from_list(
    "orange", ["#fde9dc", "#f8a77a", "#f47230", "#b94a12", "#6e2a08"]
)
BLUE = LinearSegmentedColormap.from_list(
    "blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
TEXT = "#191919"
TEXT2 = "#666666"
MARK = "#257de0"


def read_scene(scene_dir: str) -> tuple[np.ndarray, dict]:
    scene = os.path.basename(scene_dir.rstrip("/\\"))
    with rasterio.open(os.path.join(scene_dir, f"{scene}_lwir11.tif")) as src:
        dn = src.read(1)
        profile = src.profile.copy()
    with rasterio.open(os.path.join(scene_dir, f"{scene}_qa_pixel.tif")) as src:
        qa = src.read(1)
    _, lst = mask_landsat_thermal(dn, qa, nodata=0)
    return lst.astype(np.float32), profile


def same_grid(a: dict, b: dict) -> bool:
    return (
        a["crs"] == b["crs"]
        and a["width"] == b["width"]
        and a["height"] == b["height"]
        and np.allclose(tuple(a["transform"])[:6], tuple(b["transform"])[:6])
    )


def load_boundary(boundary_zip: str, crs) -> gpd.GeoDataFrame:
    path = f"/vsizip/{boundary_zip}/idn_admin2.geojson"
    gdf = gpd.read_file(path, where="adm2_name = 'Kota Bandung'")
    if len(gdf) != 1:
        raise ValueError(f"Expected one 'Kota Bandung' polygon, found {len(gdf)}")
    return gdf.to_crs(crs)


def load_points(
    survey_zip: str, period: str, boundary: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, dict]:
    path = f"/vsizip/{survey_zip}/traverses_chw_bandung_310822/{period}_trav.shp"
    pts = gpd.read_file(path)
    counts = {"points_raw": int(len(pts))}
    pts = pts[pts["temp_c"] != -9999]
    counts["points_after_missing"] = int(len(pts))
    pts = pts.to_crs(boundary.crs)
    inside = pts.within(boundary.geometry.iloc[0])
    pts = pts[inside].copy()
    counts["points_in_city"] = int(len(pts))
    return pts, counts


def pixel_means(pts: gpd.GeoDataFrame, profile: dict) -> pd.DataFrame:
    t = profile["transform"]
    x = pts.geometry.x.to_numpy()
    y = pts.geometry.y.to_numpy()
    col = np.floor((x - t.c) / t.a).astype(np.int64)
    row = np.floor((y - t.f) / t.e).astype(np.int64)
    ok = (row >= 0) & (row < profile["height"]) & (col >= 0) & (col < profile["width"])
    df = pd.DataFrame(
        {"row": row[ok], "col": col[ok], "temp_c": pts["temp_c"].to_numpy()[ok]}
    )
    g = (
        df.groupby(["row", "col"], sort=True)["temp_c"]
        .agg(["mean", "size"])
        .reset_index()
    )
    g.columns = ["row", "col", "air_temp_c", "n_points"]
    g["pixel_id"] = g["row"] * profile["width"] + g["col"]
    g["x"] = t.c + (g["col"] + 0.5) * t.a
    g["y"] = t.f + (g["row"] + 0.5) * t.e
    return g


def top_overlap(a: np.ndarray, b: np.ndarray, tiebreak: np.ndarray) -> float:
    n = a.size
    k = int(math.ceil(0.10 * n))
    top_a = np.lexsort((tiebreak, -a))[:k]
    top_b = np.lexsort((tiebreak, -b))[:k]
    return float(np.intersect1d(top_a, top_b).size) / k


def fast_spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = rankdata(a)
    rb = rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    d = math.sqrt(float(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.sum(ra * rb) / d) if d > 0 else float("nan")


def partial_spearman(a: np.ndarray, b: np.ndarray, z: np.ndarray) -> float:
    """Spearman correlation of a and b after removing a linear trend in rank(z)."""
    ra, rb, rz = rankdata(a), rankdata(b), rankdata(z)
    design = np.column_stack([np.ones_like(rz), rz])
    res_a = ra - design @ np.linalg.lstsq(design, ra, rcond=None)[0]
    res_b = rb - design @ np.linalg.lstsq(design, rb, rcond=None)[0]
    d = math.sqrt(float(np.sum(res_a * res_a) * np.sum(res_b * res_b)))
    return float(np.sum(res_a * res_b) / d) if d > 0 else float("nan")


def partial_score(air, lst, elev, x, y, n_boot: int, seed: int) -> dict:
    blocks = assign_spatial_block_ids(x, y, block_size_m=1000.0)
    ub, inv = np.unique(blocks, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(ub.size)]
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, ub.size, ub.size)])
        vals[b] = partial_spearman(air[idx], lst[idx], elev[idx])
    return {
        "n_pixels": int(air.size),
        "spearman_air_elevation": fast_spearman(air, elev),
        "spearman_surface_elevation": fast_spearman(lst, elev),
        "partial_spearman_given_elevation": partial_spearman(air, lst, elev),
        "partial_ci_low": float(np.percentile(vals, 2.5)),
        "partial_ci_high": float(np.percentile(vals, 97.5)),
    }


def score(
    air: np.ndarray,
    lst: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    order_id = np.arange(air.size)
    rho = spearman_rank_corr(air, lst)
    ov = top_overlap(air, lst, order_id)
    blocks = assign_spatial_block_ids(x, y, block_size_m=1000.0)
    ub, inv = np.unique(blocks, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(ub.size)]
    rng = np.random.default_rng(seed)
    rhos = np.empty(n_boot)
    ovs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, ub.size, ub.size)
        idx = np.concatenate([members[i] for i in pick])
        rhos[b] = fast_spearman(air[idx], lst[idx])
        ovs[b] = top_overlap(air[idx], lst[idx], np.arange(idx.size))
    return {
        "n_pixels": int(air.size),
        "n_blocks_1km": int(ub.size),
        "top10_k": int(math.ceil(0.10 * air.size)),
        "spearman": rho,
        "spearman_ci_low": float(np.percentile(rhos, 2.5)),
        "spearman_ci_high": float(np.percentile(rhos, 97.5)),
        "top10_overlap": ov,
        "top10_overlap_ci_low": float(np.percentile(ovs, 2.5)),
        "top10_overlap_ci_high": float(np.percentile(ovs, 97.5)),
        "top10_overlap_random": 0.10,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--survey-zip", required=True)
    ap.add_argument("--boundary-zip", required=True)
    ap.add_argument("--landsat-root", required=True)
    ap.add_argument(
        "--settings", required=True, help="settings JSON written before the run"
    )
    ap.add_argument("--out-analyses", required=True)
    ap.add_argument("--out-inference", required=True)
    ap.add_argument("--stamp", required=True, help="YYMMDD used in output names")
    ap.add_argument(
        "--dem",
        help="optional elevation raster; adds an exploratory partial correlation (added after the main results)",
    )
    args = ap.parse_args()

    settings = json.load(open(args.settings, encoding="utf-8"))
    seed = int(settings["metrics"]["random_seed"])
    n_boot = 2000
    t0 = time.time()
    os.makedirs(args.out_analyses, exist_ok=True)
    os.makedirs(args.out_inference, exist_ok=True)
    stem = os.path.join(args.out_analyses, f"air_temperature_check-{args.stamp}")

    # Surface temperature maps
    scene_dir = os.path.join(args.landsat_root, "full", "bandung", "2022", SCENE_2022)
    lst_2022, ref = read_scene(scene_dir)
    stack, used = [], []
    for year in MEDIAN_YEARS:
        for d in sorted(
            glob.glob(os.path.join(args.landsat_root, "full", "bandung", year, "L*"))
        ):
            scene = os.path.basename(d)
            if int(scene[21:23]) not in MEDIAN_MONTHS:
                continue
            lst, prof = read_scene(d)
            if not same_grid(prof, ref):
                raise ValueError(f"{scene} is not on the reference grid")
            stack.append(lst)
            used.append(scene)
    stack = np.stack(stack)
    valid_dates = np.isfinite(stack).sum(axis=0).astype(np.int16)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lst_median = np.nanmedian(stack, axis=0).astype(np.float32)
    del stack

    boundary = load_boundary(args.boundary_zip, ref["crs"])
    city = ~geometry_mask(
        boundary.geometry,
        out_shape=(ref["height"], ref["width"]),
        transform=ref["transform"],
    )

    # Write maps (clipped to Kota Bandung, NaN outside)
    out_prof = ref.copy()
    out_prof.update(dtype="float32", nodata=np.nan, count=1, compress="deflate")
    for name, arr in (
        (f"surface_temp_{SCENE_2022[17:25]}_c.tif", lst_2022),
        ("surface_temp_median_jun_sep_2023_2025_c.tif", lst_median),
    ):
        a = np.where(city, arr, np.nan).astype(np.float32)
        with rasterio.open(
            os.path.join(args.out_inference, name), "w", **out_prof
        ) as dst:
            dst.write(a, 1)
    vd_prof = ref.copy()
    vd_prof.update(dtype="int16", nodata=-1, count=1, compress="deflate")
    with rasterio.open(
        os.path.join(args.out_inference, "valid_dates_jun_sep_2023_2025.tif"),
        "w",
        **vd_prof,
    ) as dst:
        dst.write(np.where(city, valid_dates, -1).astype(np.int16), 1)

    map_stats = {
        "city_pixels": int(city.sum()),
        "scene_2022_valid_city_pixels": int(np.isfinite(lst_2022[city]).sum()),
        "median_valid_city_pixels": int(np.isfinite(lst_median[city]).sum()),
        "median_scenes_used": used,
        "valid_dates_city_quantiles": {
            q: float(np.percentile(valid_dates[city], q))
            for q in (0, 5, 25, 50, 75, 95, 100)
        },
    }

    rows, tables, counts_all = [], {}, {}
    for period in PERIODS:
        pts, counts = load_points(args.survey_zip, period, boundary)
        pix = pixel_means(pts, ref)
        r, c = pix["row"].to_numpy(), pix["col"].to_numpy()
        pix["surface_temp_scene_c"] = lst_2022[r, c]
        pix["surface_temp_median_c"] = lst_median[r, c]
        pix["valid_dates"] = valid_dates[r, c]
        counts["pixels_with_points"] = int(len(pix))
        counts["points_per_pixel_median"] = float(pix["n_points"].median())
        counts["points_per_pixel_max"] = int(pix["n_points"].max())
        counts_all[period] = counts
        tables[period] = pix
        for map_name, col, min_dates in (
            ("scene_20220802", "surface_temp_scene_c", None),
            ("median_jun_sep_2023_2025", "surface_temp_median_c", 1),
            ("median_jun_sep_2023_2025_min5dates", "surface_temp_median_c", 5),
        ):
            keep = np.isfinite(pix[col].to_numpy())
            if min_dates is not None:
                keep &= pix["valid_dates"].to_numpy() >= min_dates
            sub = pix[keep]
            s = score(
                sub["air_temp_c"].to_numpy(float),
                sub[col].to_numpy(float),
                sub["x"].to_numpy(float),
                sub["y"].to_numpy(float),
                n_boot,
                seed,
            )
            s.update(
                {
                    "period": period,
                    "map": map_name,
                    "points_used": int(sub["n_points"].sum()),
                    "air_temp_mean_c": float(sub["air_temp_c"].mean()),
                    "surface_temp_mean_c": float(sub[col].mean()),
                }
            )
            rows.append(s)

    if args.dem:
        from pyproj import Transformer

        explo = []
        with rasterio.open(args.dem) as dem:
            to_dem = Transformer.from_crs(ref["crs"], dem.crs, always_xy=True)
            for period, pix in tables.items():
                lon, lat = to_dem.transform(pix["x"].to_numpy(), pix["y"].to_numpy())
                elev = np.array([v[0] for v in dem.sample(zip(lon, lat))], dtype=float)
                if dem.nodata is not None:
                    elev[elev == dem.nodata] = np.nan
                pix["elevation_m"] = elev
                for map_name, col in (
                    ("scene_20220802", "surface_temp_scene_c"),
                    ("median_jun_sep_2023_2025", "surface_temp_median_c"),
                ):
                    sub = pix[np.isfinite(pix[col]) & np.isfinite(pix["elevation_m"])]
                    e = partial_score(
                        sub["air_temp_c"].to_numpy(float),
                        sub[col].to_numpy(float),
                        sub["elevation_m"].to_numpy(float),
                        sub["x"].to_numpy(float),
                        sub["y"].to_numpy(float),
                        n_boot,
                        seed,
                    )
                    e.update(
                        {
                            "period": period,
                            "map": map_name,
                            "elevation_min_m": float(sub["elevation_m"].min()),
                            "elevation_max_m": float(sub["elevation_m"].max()),
                        }
                    )
                    explo.append(e)
        explo = pd.DataFrame(explo)
        lead = ["period", "map", "n_pixels"]
        explo = explo[lead + [c for c in explo.columns if c not in lead]]
        explo.to_csv(
            f"{stem}_exploratory_elevation.csv", index=False, float_format="%.4f"
        )
        print(explo.to_string())

    scores = pd.DataFrame(rows)
    lead = ["period", "map", "n_pixels", "points_used", "n_blocks_1km"]
    scores = scores[lead + [c for c in scores.columns if c not in lead]]
    scores.to_csv(f"{stem}_scores.csv", index=False, float_format="%.4f")

    for period, pix in tables.items():
        pix.drop(columns=["pixel_id"]).to_csv(
            os.path.join(args.out_inference, f"pixel_table_{period}.csv"),
            index=False,
            float_format="%.3f",
        )

    # Scatter: afternoon air temperature vs each surface temperature map
    main = tables["af"]
    sc = scores.set_index(["period", "map"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), dpi=150, sharey=True)
    for ax, (col, key, title) in zip(
        axes,
        (
            ("surface_temp_scene_c", "scene_20220802", "Landsat 2 Aug 2022"),
            (
                "surface_temp_median_c",
                "median_jun_sep_2023_2025",
                "Landsat median Jun-Sep 2023-2025",
            ),
        ),
    ):
        sub = main[np.isfinite(main[col])]
        ax.scatter(
            sub[col],
            sub["air_temp_c"],
            s=14,
            color=MARK,
            alpha=0.45,
            linewidths=0.4,
            edgecolors="white",
        )
        s = sc.loc[("af", key)]
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.text(
            0.02,
            0.97,
            f"Spearman {s.spearman:.2f} (95% CI {s.spearman_ci_low:.2f} to {s.spearman_ci_high:.2f})\n"
            f"hottest 10% overlap {s.top10_overlap:.0%} (CI {s.top10_overlap_ci_low:.0%}-{s.top10_overlap_ci_high:.0%}); random 10%\n"
            f"{int(s.n_pixels):,} pixels, {int(s.points_used):,} points",
            transform=ax.transAxes,
            va="top",
            fontsize=7.5,
            color=TEXT,
        )
        ax.set_xlabel("Surface temperature, ~10:00 (°C)", color=TEXT2, fontsize=9)
        ax.grid(color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=8)
    axes[0].set_ylabel(
        "Air temperature, afternoon survey (°C)\nmean per 30 m pixel",
        color=TEXT2,
        fontsize=9,
    )
    fig.suptitle(
        "Kota Bandung: afternoon air temperature (31 Jul 2022) vs Landsat surface temperature",
        fontsize=10.5,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(f"{stem}_scatter.png")
    plt.close(fig)

    # Map: surface temperature (orange) and pixel-mean air temperature (blue)
    t = ref["transform"]
    extent = (t.c, t.c + t.a * ref["width"], t.f + t.e * ref["height"], t.f)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    shown = np.where(city, lst_2022, np.nan)
    vmin, vmax = np.nanpercentile(shown, [2, 98])
    im = axes[0].imshow(
        shown, extent=extent, cmap=ORANGE, vmin=vmin, vmax=vmax, interpolation="nearest"
    )
    boundary.boundary.plot(ax=axes[0], color=TEXT2, linewidth=0.6)
    cb = fig.colorbar(im, ax=axes[0], shrink=0.75)
    cb.set_label(
        "Surface temperature, Landsat 2 Aug 2022 ~10:00 (°C)", fontsize=8, color=TEXT2
    )
    axes[0].set_title(
        "Surface temperature (satellite)", fontsize=10, color=TEXT, loc="left"
    )
    boundary.boundary.plot(ax=axes[1], color=TEXT2, linewidth=0.6)
    order = np.argsort(main["air_temp_c"].to_numpy())
    pts = axes[1].scatter(
        main["x"].to_numpy()[order],
        main["y"].to_numpy()[order],
        c=main["air_temp_c"].to_numpy()[order],
        cmap=BLUE,
        s=7,
        linewidths=0,
    )
    cb = fig.colorbar(pts, ax=axes[1], shrink=0.75)
    cb.set_label(
        "Air temperature, afternoon survey 31 Jul 2022 (°C)", fontsize=8, color=TEXT2
    )
    axes[1].set_title(
        "Air temperature (vehicle sensors, mean per pixel)",
        fontsize=10,
        color=TEXT,
        loc="left",
    )
    bx0, by0, bx1, by1 = boundary.total_bounds
    pad = 500.0
    for ax in axes:
        ax.set_xlim(bx0 - pad, bx1 + pad)
        ax.set_ylim(by0 - pad, by1 + pad)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(
        0.01,
        0.02,
        "Grid: Landsat 30 m, EPSG:32648. Boundary: Kota Bandung (HDX COD-AB).",
        fontsize=7,
        color=TEXT2,
    )
    fig.tight_layout()
    fig.savefig(f"{stem}_map.png")
    plt.close(fig)

    run = {
        "settings_file": os.path.basename(args.settings),
        "n_boot": n_boot,
        "seed": seed,
        "map_stats": map_stats,
        "survey_counts": counts_all,
        "runtime_s": round(time.time() - t0, 1),
    }
    json.dump(run, open(f"{stem}_run.json", "w", encoding="utf-8"), indent=2)
    print(scores.to_string())
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
