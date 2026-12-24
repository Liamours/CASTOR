"""Task 3 (shade_simulation): shade hours and mean radiant temperature (Tmrt)
for a small part of Bandung on a 4 m grid with SOLWEIG (UMEP).

Tmrt is the heat a standing person receives from the sun and nearby surfaces.
It is not air temperature.

Heights enter once: buildings from Open Buildings 2.5D, trees from the Meta
canopy height model, and flat ground. The Copernicus elevation file already
contains buildings and trees, so it is not used here.

Stages::

    python experiments/shade_simulation.py prepare ...   # 4 m rasters, walls, sky view factor
    python experiments/shade_simulation.py run ...       # SOLWEIG for each chosen day
    python experiments/shade_simulation.py summarise ... # maps and tables
    python experiments/shade_simulation.py propose ...   # street-tree positions (not run)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import threading
import time

# pvlib (imported by UMEP) must load before GDAL-linked libraries on Windows,
# so this block keeps its order.
# isort: off
import umep.solweig_algorithm as solweig
from umep.util.SEBESOLWEIGCommonFiles import sun_position as _sp
import numpy as np
import pandas as pd
import psutil
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

# isort: on

_sun_position = _sp.sun_position


def _sun_position_scalar(time_, location):
    """UMEP returns 1-element arrays; NumPy 2 refuses to store them in one array cell."""
    out = _sun_position(time_, location)
    return {k: float(np.ravel(v)[0]) for k, v in out.items()}


_sp.sun_position = _sun_position_scalar

GRID_M = 4.0
PRESENCE_MIN = 0.5
CANOPY_MIN_M = 2.0
CANOPY_SHARE_MIN = 0.5
EDGE_BUFFER_M = 60.0
P_STANDARD_PA = 93_300.0


def box_profile(box: list[float]) -> dict:
    left, bottom, right, top = box
    w = int(round((right - left) / GRID_M))
    h = int(round((top - bottom) / GRID_M))
    return {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": "float32",
        "crs": rasterio.crs.CRS.from_epsg(32748),
        "transform": from_origin(left, top, GRID_M, GRID_M),
        "nodata": -9999.0,
    }


def write(path: str, arr: np.ndarray, prof: dict) -> None:
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(prof["dtype"]), 1)


def prepare(args) -> None:
    os.makedirs(args.work, exist_ok=True)
    box = json.load(open(args.settings, encoding="utf-8"))["area"][
        "bounds_left_bottom_right_top"
    ]
    prof = box_profile(box)
    h, w = prof["height"], prof["width"]

    # Buildings: height where presence >= 0.5
    with rasterio.open(args.buildings) as src:
        win = rasterio.windows.from_bounds(*box, transform=src.transform)
        win = win.round_offsets().round_lengths()
        height = src.read(2, window=win).astype(np.float32)
        presence = src.read(3, window=win).astype(np.float32)
        nod = src.nodata
    if height.shape != (h, w):
        raise ValueError(f"Building window {height.shape} != grid {(h, w)}")
    if nod is not None:
        height[height == nod] = 0.0
        presence[presence == nod] = 0.0
    building = presence >= PRESENCE_MIN
    dsm = np.where(building, np.maximum(height, 0.0), 0.0).astype(np.float32)

    # Canopy: max height of sub-pixels, kept where >= 50% of sub-pixels are >= 2 m
    b3857 = transform_bounds("EPSG:32748", "EPSG:3857", *box, densify_pts=21)
    tiles = []
    for p in sorted(glob.glob(os.path.join(args.canopy_dir, "*_chm_*.tif"))):
        with rasterio.open(p) as src:
            b = src.bounds
            if (
                b.right > b3857[0]
                and b.left < b3857[2]
                and b.top > b3857[1]
                and b.bottom < b3857[3]
            ):
                tiles.append(p)
    srcs = [rasterio.open(p) for p in tiles]
    chm, chm_tr = merge(srcs, bounds=b3857, nodata=255)
    crs3857 = srcs[0].crs
    for s in srcs:
        s.close()
    chm = chm[0].astype(np.float32)
    chm[chm == 255] = np.nan
    hmax = np.zeros((h, w), np.float32)
    reproject(
        chm,
        hmax,
        src_transform=chm_tr,
        src_crs=crs3857,
        src_nodata=np.nan,
        dst_transform=prof["transform"],
        dst_crs=prof["crs"],
        resampling=Resampling.max,
    )
    share = np.zeros((h, w), np.float32)
    ind = np.where(np.isfinite(chm), (chm >= CANOPY_MIN_M).astype(np.float32), np.nan)
    reproject(
        ind,
        share,
        src_transform=chm_tr,
        src_crs=crs3857,
        src_nodata=np.nan,
        dst_transform=prof["transform"],
        dst_crs=prof["crs"],
        resampling=Resampling.average,
    )
    cdsm = np.where((share >= CANOPY_SHARE_MIN) & ~building, hmax, 0.0).astype(
        np.float32
    )

    # Water from ESA WorldCover
    with rasterio.open(args.worldcover) as src:
        wc = np.zeros((h, w), np.uint8)
        reproject(
            src.read(1),
            wc,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=prof["transform"],
            dst_crs=prof["crs"],
            resampling=Resampling.nearest,
        )
    water = (wc == 80) & ~building

    write(os.path.join(args.work, "dsm.tif"), dsm, prof)
    write(os.path.join(args.work, "cdsm.tif"), cdsm, prof)
    p8 = dict(prof, dtype="uint8", nodata=255)
    write(os.path.join(args.work, "building.tif"), building.astype(np.uint8), p8)
    write(os.path.join(args.work, "water.tif"), water.astype(np.uint8), p8)

    t0 = time.time()
    from umep import skyviewfactor_algorithm, wall_heightaspect_algorithm

    wall_heightaspect_algorithm.generate_wall_hts(
        os.path.join(args.work, "dsm.tif"),
        box,
        os.path.join(args.work, "walls"),
        wall_limit=1,
    )
    skyviewfactor_algorithm.generate_svf(
        os.path.join(args.work, "dsm.tif"),
        box,
        os.path.join(args.work, "svf"),
        cdsm_path=os.path.join(args.work, "cdsm.tif"),
        trans_veg_perc=3,
        trunk_ratio_perc=25,
    )
    stats = {
        "grid": [h, w],
        "building_share": float(building.mean()),
        "canopy_share": float((cdsm > 0).mean()),
        "water_share": float(water.mean()),
        "canopy_tiles": [os.path.basename(t) for t in tiles],
        "building_height_p50_p95_m": [
            float(np.percentile(dsm[building], q)) for q in (50, 95)
        ]
        if building.any()
        else None,
        "canopy_height_p50_p95_m": [
            float(np.percentile(cdsm[cdsm > 0], q)) for q in (50, 95)
        ]
        if (cdsm > 0).any()
        else None,
        "walls_svf_runtime_s": round(time.time() - t0, 1),
    }
    json.dump(stats, open(os.path.join(args.work, "prepare_stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


def met_frame(era5_csv: str, day: str, hours=(4, 19)) -> pd.DataFrame:
    """Hourly weather from the first to the last of ``hours`` (WIB) of ``day`` with a
    UTC index, as SOLWEIG reads EPW."""
    h = pd.read_csv(era5_csv, parse_dates=["time"]).set_index("time")
    h = h.loc[f"{day} {hours[0]:02d}:00" : f"{day} {hours[1]:02d}:00"]
    if (
        len(h) != hours[1] - hours[0] + 1
        or h[["temperature_2m", "relative_humidity_2m", "shortwave_radiation"]]
        .isna()
        .any()
        .any()
    ):
        raise ValueError(f"Incomplete weather for {day}")
    idx = (h.index - pd.Timedelta(hours=7)).tz_localize("UTC")
    return pd.DataFrame(
        {
            "temp_air": h["temperature_2m"].to_numpy(),
            "relative_humidity": h["relative_humidity_2m"].to_numpy(),
            "atmospheric_pressure": P_STANDARD_PA,
            "ghi": h["shortwave_radiation"].to_numpy(),
            "dni": np.nan,
            "dhi": np.nan,
            "ghi_infrared": np.nan,
            "total_sky_cover": np.nan,
            "precipitable_water": np.nan,
            "snow_depth": np.nan,
            "wind_speed": h["wind_speed_10m"].to_numpy() / 3.6,
            "wind_direction": np.nan,
        },
        index=idx,
    )


class PeakMemory:
    def __init__(self):
        self.proc = psutil.Process()
        self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._poll, daemon=True)

    def _poll(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def run(args) -> None:
    settings = json.load(open(args.settings, encoding="utf-8"))
    box = settings["area"]["bounds_left_bottom_right_top"]
    days = settings["days"]["chosen"]
    timing = []
    for day in days:
        met = met_frame(args.era5_csv, day, args.hours)
        solweig.read_epw = lambda _path, _met=met: (_met, {})
        start = (met.index[0]).strftime("%Y-%m-%d")
        end = (met.index[-1]).strftime("%Y-%m-%d")
        out = os.path.join(args.work, "solweig", day)
        t0 = time.time()
        with PeakMemory() as pm:
            solweig.generate_solweig(
                dsm_path=os.path.join(args.work, "dsm.tif"),
                wall_ht_path=os.path.join(args.work, "walls", "wall_hts.tif"),
                wall_aspect_path=os.path.join(args.work, "walls", "wall_aspects.tif"),
                svf_path=os.path.join(args.work, "svf", "svfs.zip"),
                epw_path="era5-from-open-meteo",
                bbox=box,
                out_dir=out,
                start_date_Ymd=start,
                end_date_Ymd=end,
                hours=list(range(24)),
                veg_dsm_path=os.path.join(args.work, "cdsm.tif"),
                trans_veg=3,
                trunk_zone_ht_perc=25,
                conif_trees=True,
                albedo_bldg=0.2,
                albedo_ground=0.15,
                emmisiv_bldg=0.9,
                emmisiv_ground=0.95,
                body_shortwave_absorp=0.7,
                body_longwave_absorp=0.95,
                estimate_radiation_from_global=True,
            )
        timing.append(
            {
                "day": day,
                "hours": len(met),
                "runtime_s": round(time.time() - t0, 1),
                "peak_rss_mb": round(pm.peak / 2**20),
            }
        )
        print(timing[-1], flush=True)
    json.dump(timing, open(os.path.join(args.work, "run_timing.json"), "w"), indent=2)


def read(p: str) -> np.ndarray:
    with rasterio.open(p) as src:
        return src.read(1).astype(np.float32)


def local_hour(path: str) -> tuple[int, bool]:
    """SOLWEIG names end with _HHMM{D|N}; HH is UTC. Returns (WIB hour, daytime)."""
    code = os.path.basename(path).rsplit("_", 1)[-1].split(".")[0]
    return (int(code[:2]) + 7) % 24, code.endswith("D")


def summarise(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    settings = json.load(open(args.settings, encoding="utf-8"))
    box = settings["area"]["bounds_left_bottom_right_top"]
    prof = box_profile(box)
    building = read(os.path.join(args.work, "building.tif")) > 0
    water = read(os.path.join(args.work, "water.tif")) > 0
    canopy = read(os.path.join(args.work, "cdsm.tif")) > 0
    h, w = building.shape
    buf = int(EDGE_BUFFER_M / GRID_M)
    inner = np.zeros((h, w), bool)
    inner[buf : h - buf, buf : w - buf] = True
    ground = inner & ~building & ~water
    open_ground = ground & ~canopy
    os.makedirs(args.out_inference, exist_ok=True)
    rows, maps = [], {}
    for day in settings["days"]["chosen"]:
        d = os.path.join(args.work, "solweig", day)
        shade_7_17 = np.zeros((h, w), np.float32)
        shade_10_15 = np.zeros((h, w), np.float32)
        tmrt_10_15, tmrt_max = [], np.full((h, w), -np.inf, np.float32)
        for p in sorted(glob.glob(os.path.join(d, "shadows", "Shadow_*.tif"))):
            hr, daytime = local_hour(p)
            if not daytime:
                continue
            sh = 1.0 - read(p)
            if 7 <= hr <= 17:
                shade_7_17 += sh
            if 10 <= hr <= 15:
                shade_10_15 += sh
        for p in sorted(glob.glob(os.path.join(d, "Tmrt", "Tmrt_*.tif"))):
            hr, daytime = local_hour(p)
            t = read(p)
            tmrt_max = np.maximum(tmrt_max, t)
            if 10 <= hr <= 15:
                tmrt_10_15.append(t)
        tm = np.mean(tmrt_10_15, axis=0).astype(np.float32)
        out = {
            "shade_hours_07_17": shade_7_17,
            "shade_hours_10_15": shade_10_15,
            "tmrt_mean_10_15_c": tm,
            "tmrt_max_c": tmrt_max,
        }
        for k, a in out.items():
            a = np.where(ground, a, np.nan).astype(np.float32)
            write(
                os.path.join(args.out_inference, f"{k}_{day}.tif"),
                a,
                dict(prof, nodata=np.nan),
            )
        maps[day] = out
        for label, m in (
            ("open_ground", open_ground),
            ("under_canopy", ground & canopy),
            ("all_ground", ground),
        ):
            rows.append(
                {
                    "day": day,
                    "surface": label,
                    "pixels": int(m.sum()),
                    "shade_hours_10_15_mean": float(shade_10_15[m].mean()),
                    "share_under_1h_shade_10_15": float((shade_10_15[m] < 1.0).mean()),
                    "shade_hours_07_17_mean": float(shade_7_17[m].mean()),
                    "tmrt_mean_10_15_c_mean": float(tm[m].mean()),
                    "tmrt_mean_10_15_c_p95": float(np.percentile(tm[m], 95)),
                    "tmrt_max_c_mean": float(tmrt_max[m].mean()),
                }
            )
    df = pd.DataFrame(rows)
    stem = os.path.join(args.out_analyses, f"shade_simulation-{args.stamp}")
    df.to_csv(f"{stem}_summary.csv", index=False, float_format="%.3f")
    print(df.to_string())

    main = settings["days"]["main_day_for_maps"]
    m = maps[main]
    orange = LinearSegmentedColormap.from_list(
        "orange", ["#fde9dc", "#f8a77a", "#f47230", "#b94a12", "#6e2a08"]
    )
    blue = LinearSegmentedColormap.from_list(
        "blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), dpi=150)
    grey = np.where(building, 1.0, np.nan)
    for ax, key, cmap, label in (
        (axes[0], "shade_hours_10_15", blue, "Shade hours 10:00-15:00 WIB (0-6)"),
        (
            axes[1],
            "tmrt_mean_10_15_c",
            orange,
            "Mean radiant temperature, mean 10:00-15:00 WIB (°C)",
        ),
    ):
        ax.imshow(
            grey,
            cmap=LinearSegmentedColormap.from_list("g", ["#bdbdbd", "#bdbdbd"]),
            interpolation="nearest",
        )
        a = np.where(ground, m[key], np.nan)
        if key.startswith("shade"):
            im = ax.imshow(a, cmap=blue, vmin=0, vmax=6, interpolation="nearest")
        else:
            lo, hi = np.nanpercentile(a, [2, 98])
            im = ax.imshow(a, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label(label, fontsize=8, color="#666666")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_title(
        "Shade on the ground (buildings in grey)",
        fontsize=10,
        loc="left",
        color="#191919",
    )
    axes[1].set_title(
        "Heat felt by a standing person (Tmrt, not air temperature)",
        fontsize=10,
        loc="left",
        color="#191919",
    )
    fig.suptitle(
        f"Central Bandung, 2 km x 2 km, 4 m grid, SOLWEIG, {main}",
        fontsize=10.5,
        x=0.01,
        ha="left",
        color="#191919",
    )
    fig.text(
        0.01,
        0.01,
        "Grey: building roofs (excluded). Edge 60 m and water excluded from the tables.",
        fontsize=7,
        color="#666666",
    )
    fig.tight_layout()
    fig.savefig(f"{stem}_map.png")
    plt.close(fig)


TREE_SPACING_M = 10.0
TREE_OFFSET_M = 6.0
TREE_HEIGHT_M = 10.0
TREE_CROWN_M = 8.0


def propose(args) -> None:
    """Planting proposal only (not run): positions along candidate streets that are
    open ground with less than 1 hour of shade 10:00-15:00 WIB on the main day."""
    import geopandas as gpd
    import pyogrio
    from shapely.geometry import box as sbox

    settings = json.load(open(args.settings, encoding="utf-8"))
    bnd = settings["area"]["bounds_left_bottom_right_top"]
    prof = box_profile(bnd)
    main_day = settings["days"]["main_day_for_maps"]
    shade = read(os.path.join(args.out_inference, f"shade_hours_10_15_{main_day}.tif"))
    building = read(os.path.join(args.work, "building.tif")) > 0
    canopy = read(os.path.join(args.work, "cdsm.tif")) > 0
    cand = pd.read_csv(args.candidates)
    cand = cand[
        (cand["project_type"] == "street_trees") & (cand["status"] == "unverified")
    ]
    ids = set(cand["osm_id"].str[1:])
    lines = pyogrio.read_dataframe(
        args.osm_pbf, layer="lines", columns=["osm_id", "name", "highway"]
    )
    lines = lines[lines["osm_id"].isin(ids)].to_crs("EPSG:32748")
    buf = EDGE_BUFFER_M
    inner = sbox(bnd[0] + buf, bnd[1] + buf, bnd[2] - buf, bnd[3] - buf)
    lines = lines[lines.intersects(inner)].copy()
    lines["geometry"] = lines.intersection(inner)
    pts = []
    for _, r in lines.iterrows():
        geoms = getattr(r.geometry, "geoms", [r.geometry])
        for g in geoms:
            if g.length < TREE_SPACING_M:
                continue
            for side in (-1, 1):
                off = g.offset_curve(side * TREE_OFFSET_M)
                if off.is_empty:
                    continue
                n = int(off.length // TREE_SPACING_M)
                for k in range(n + 1):
                    pts.append(
                        (
                            off.interpolate(k * TREE_SPACING_M),
                            r["osm_id"],
                            r["name"],
                            r["highway"],
                        )
                    )
    gdf = gpd.GeoDataFrame(
        pts, columns=["geometry", "osm_way_id", "street", "highway"], crs="EPSG:32748"
    )
    t = prof["transform"]
    col = ((gdf.geometry.x - t.c) / t.a).astype(int)
    row = ((gdf.geometry.y - t.f) / t.e).astype(int)
    ok = (row >= 0) & (row < prof["height"]) & (col >= 0) & (col < prof["width"])
    gdf, row, col = gdf[ok], row[ok], col[ok]
    r_, c_ = row.to_numpy(), col.to_numpy()
    keep = (~building[r_, c_]) & (~canopy[r_, c_]) & (shade[r_, c_] < 1.0)
    gdf = gdf[np.asarray(keep)].copy()
    gdf = gdf.loc[~gdf.geometry.buffer(TREE_SPACING_M / 2 - 0.01).duplicated()]
    gdf["height_m"] = TREE_HEIGHT_M
    gdf["crown_width_m"] = TREE_CROWN_M
    os.makedirs(args.out_inference, exist_ok=True)
    out = os.path.join(args.out_inference, "planting_proposal_trees.geojson")
    gdf.to_crs("EPSG:4326").to_file(out, driver="GeoJSON")
    summary = {
        "trees": int(len(gdf)),
        "streets": int(gdf["osm_way_id"].nunique()),
        "rule": f"every {TREE_SPACING_M:g} m, {TREE_OFFSET_M:g} m either side of candidate street centrelines; "
        f"only open ground (no building, no canopy >= 2 m) with < 1 h shade 10:00-15:00 WIB on {main_day}",
        "tree": {
            "height_m": TREE_HEIGHT_M,
            "crown_width_m": TREE_CROWN_M,
            "crown_base_m": TREE_HEIGHT_M * 0.25,
        },
        "top_streets": gdf["street"]
        .fillna("(no name)")
        .value_counts()
        .head(10)
        .to_dict(),
    }
    json.dump(
        summary,
        open(os.path.join(args.out_inference, "planting_proposal_summary.json"), "w"),
        indent=2,
    )
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--settings", required=True)
    p.add_argument("--buildings", required=True)
    p.add_argument("--canopy-dir", required=True)
    p.add_argument("--worldcover", required=True)
    p.add_argument("--work", required=True)
    r = sub.add_parser("run")
    r.add_argument("--settings", required=True)
    r.add_argument("--era5-csv", required=True)
    # 7 17 is for timing only: the maps need the hours before sunrise.
    r.add_argument("--hours", type=int, nargs=2, default=(4, 19))
    r.add_argument("--work", required=True)
    s = sub.add_parser("summarise")
    s.add_argument("--settings", required=True)
    s.add_argument("--work", required=True)
    s.add_argument("--out-analyses", required=True)
    s.add_argument("--out-inference", required=True)
    s.add_argument("--stamp", required=True)
    q = sub.add_parser("propose")
    q.add_argument("--settings", required=True)
    q.add_argument("--work", required=True)
    q.add_argument("--out-inference", required=True)
    q.add_argument("--candidates", required=True)
    q.add_argument("--osm-pbf", required=True)
    args = ap.parse_args()
    {"prepare": prepare, "run": run, "summarise": summarise, "propose": propose}[
        args.cmd
    ](args)


if __name__ == "__main__":
    main()
