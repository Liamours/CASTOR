"""Task 3 (shade_simulation), second version: a fast substitute for SOLWEIG.

SOLWEIG spends most of its time on the sky view factor and on radiation from
every direction. The substitute keeps the exact part that is cheap (hourly
shadows of buildings and trees), replaces the sky view factor with 16 horizon
angles, and learns mean radiant temperature (Tmrt) from SOLWEIG runs with
LightGBM. It is tested on tiles that were not used for training.

Tmrt is the heat a standing person receives from the sun and nearby surfaces. It
is not air temperature, and there is no field measurement of it in Bandung.

    python experiments/shade_substitute.py tiles ...      # choose tiles, write settings
    python experiments/shade_simulation.py prepare|run ...  # SOLWEIG on each tile
    python experiments/shade_substitute.py test|days|figure|timing ...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import time

# pvlib must load before GDAL-linked libraries on Windows.
# isort: off
import pvlib
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from pyproj import CRS, Transformer
from scipy.ndimage import uniform_filter

# isort: on

TASK = "shade_simulation"
SEED = 20261223
GRID_M = 4.0
SIDE_M = 1000.0
N_TILES, N_FOLDS = 15, 5
EDGE_M = 100.0
HOURS = range(7, 18)
MAIN_DAY = "2025-08-02"
LEAF_LIGHT = 0.03
TRUNK = 0.25
SKY_STEPS = (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27)
SKY_ANGLES = 16
ROWS_PER_TILE = 60_000
TREES = dict(
    n_estimators=80,
    learning_rate=0.2,
    num_leaves=31,
    min_child_samples=100,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="l1",
    random_state=SEED,
    verbose=-1,
)


def stem(a):
    return os.path.join(a.out_analyses, f"{TASK}-{a.stamp}")


def tiles(a):
    """Boxes of 1 km inside Kota Bandung, spread over building density."""
    with open(a.first_settings, encoding="utf8") as f:
        first = json.load(f)
    x0, y0, x1, y1 = first["area"]["bounds_left_bottom_right_top"]
    z = np.load(a.gap_features)
    names = list(map(str, z["names"]))
    dense, mask = z["X"][names.index("bld_presence")], z["mask"]
    t = Affine(*z["transform"])
    to = Transformer.from_crs(CRS.from_wkt(str(z["crs"])), "EPSG:32748", always_xy=True)
    r, c = np.nonzero(mask)
    x, y = to.transform(t.c + (c + 0.5) * t.a, t.f + (r + 0.5) * t.e)
    b, rng = dense[r, c], np.random.default_rng(SEED)
    boxes = []
    for i in rng.permutation(len(x)):
        left = x0 + np.round((x[i] - SIDE_M / 2 - x0) / GRID_M) * GRID_M
        low = y0 + np.round((y[i] - SIDE_M / 2 - y0) / GRID_M) * GRID_M
        box = (left, low, left + SIDE_M, low + SIDE_M)
        inside = (x > box[0]) & (x < box[2]) & (y > box[1]) & (y < box[3])
        if inside.sum() * 900 < 0.8 * SIDE_M**2:
            continue
        others = [(x0, y0, x1, y1), *[k[0] for k in boxes]]
        if any(
            box[0] < k[2] and box[2] > k[0] and box[1] < k[3] and box[3] > k[1]
            for k in others
        ):
            continue
        boxes.append((box, float(np.nanmean(b[inside]))))
        if len(boxes) == 60:
            break
    boxes.sort(key=lambda k: k[1])
    pick = np.unique(np.linspace(0, len(boxes) - 1, N_TILES).round().astype(int))
    chosen = [boxes[i] for i in pick]
    for n, (box, _) in enumerate(chosen):
        d = os.path.join(a.work, f"tile_{n:02d}")
        os.makedirs(d, exist_ok=True)
        s = {"area": {"bounds_left_bottom_right_top": box}, "days": first["days"]}
        with open(os.path.join(d, "settings.json"), "w") as f:
            json.dump(s, f, indent=2)
    import lightgbm

    d = {
        "task": TASK,
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recorded_before_results": True,
        "note": "Second version, after issue #1 was rewritten on 23 December 2026. "
        "SOLWEIG settings and the three clear days are those of the first version.",
        "days": first["days"]["chosen"],
        "tiles": [{"box_epsg32748": b, "mean_building_presence": s} for b, s in chosen],
        "test": f"{N_FOLDS} folds of whole tiles; ground cells more than "
        f"{EDGE_M:.0f} m from the tile edge",
        "outputs": "shade hours and mean Tmrt, 10:00-15:00 WIB; hourly Tmrt 07-17",
        "model": TREES,
        "sky": f"{SKY_ANGLES} directions, cells at {SKY_STEPS} steps",
        "pass_bar": "at least 10 times faster than SOLWEIG, MAE below 2 C for Tmrt "
        "and below 0.5 h for shade, on tiles left out",
        "planting_scenario": "not run, waits for the approval of the owner",
        "seed": SEED,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pvlib": pvlib.__version__,
            "lightgbm": lightgbm.__version__,
        },
    }
    with open(stem(a) + "_settings.json", "w", encoding="utf8") as f:
        json.dump(d, f, indent=2, default=float)
    print(len(chosen), "tiles", [round(s, 2) for _, s in chosen])


def move(x, dr, dc):
    """Value found ``dr`` rows and ``dc`` columns away, 0 outside the tile."""
    out = np.zeros_like(x)
    h, w = x.shape
    if abs(dr) >= h or abs(dc) >= w:
        return out
    r, c = slice(max(0, -dr), min(h, h - dr)), slice(max(0, -dc), min(w, w - dc))
    rs, cs = slice(max(0, dr), min(h, h + dr)), slice(max(0, dc), min(w, w + dc))
    out[r, c] = x[rs, cs]
    return out


def sunlit(building, tree, altitude, azimuth):
    """Share of direct sun at the ground: 0 behind buildings, 0.03 behind crowns.

    Follows the shadow rule of UMEP ``shadowingfunction_wallheight_23``: a cell is
    behind a crown if the ray passes between crown base and top in any step.
    """
    az, tan = np.radians(azimuth), np.tan(np.radians(altitude))
    dr, dc = -np.cos(az), np.sin(az)
    scale = max(abs(dr), abs(dc))
    rise = GRID_M / scale * tan
    top = max(building.max(), tree.max())
    dark = np.zeros(building.shape, bool)
    crown = np.zeros(building.shape, bool)
    base = tree * TRUNK
    for k in range(1, int(top / rise) + 2):
        i, j = int(np.round(dr / scale * k)), int(np.round(dc / scale * k))
        z = rise * k
        dark |= move(building, i, j) > z
        crown |= (move(tree, i, j) > z - rise) & (move(base, i, j) <= z)
    dark &= building == 0
    return np.where(dark, 0.0, np.where(crown, LEAF_LIGHT, 1.0)).astype(np.float32)


def sky(building, tree):
    """Open sky by quadrant, from buildings alone and with trees."""
    out = np.zeros((4, *building.shape), np.float32)
    leaf = np.zeros(building.shape, np.float32)
    for n in range(SKY_ANGLES):
        az = 2 * np.pi * n / SKY_ANGLES
        hb = np.zeros(building.shape, np.float32)
        ht = np.zeros(building.shape, np.float32)
        for k in SKY_STEPS:
            i, j = int(round(-np.cos(az) * k)), int(round(np.sin(az) * k))
            d = np.hypot(i, j) * GRID_M
            np.maximum(hb, move(building, i, j) / d, out=hb)
            np.maximum(ht, move(tree, i, j) / d, out=ht)
        out[n * 4 // SKY_ANGLES] += 4 / SKY_ANGLES / (1 + hb**2)
        leaf += 1 / SKY_ANGLES / (1 + np.maximum(hb, ht) ** 2)
    return out, leaf


def sun(day, box):
    to = Transformer.from_crs("EPSG:32748", "EPSG:4326", always_xy=True)
    lon, lat = to.transform((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    t = pd.date_range(f"{day} 04:00", f"{day} 19:00", freq="h", tz="Asia/Jakarta")
    p = pvlib.solarposition.get_solarposition(t - pd.Timedelta(minutes=30), lat, lon)
    return {h.hour: (e, z) for h, e, z in zip(t, p["elevation"], p["azimuth"])}


def weather(path, day):
    h = pd.read_csv(path, parse_dates=["time"]).set_index("time")
    return h.loc[f"{day} 04:00" : f"{day} 19:00"]


def predictors(building, tree, days, box, met):
    """One table per day and hour, a row for every cell; and sunlit share."""
    quadrant, leaf = sky(building, tree)
    cover = (building > 0).astype(np.float32)
    fixed = {
        "sky_n": quadrant[0],
        "sky_e": quadrant[1],
        "sky_s": quadrant[2],
        "sky_w": quadrant[3],
        "sky_mean": quadrant.mean(0),
        "sky_trees": leaf,
        "tree_height": tree,
        "built_5": uniform_filter(cover, 5),
        "built_15": uniform_filter(cover, 15),
    }
    tables, light = {}, {}
    for day in days:
        where, w = sun(day, box), weather(met, day)
        past = np.zeros(building.shape, np.float32)
        before = np.zeros(building.shape, np.float32)
        for t, row in w.iterrows():
            alt, az = where[t.hour]
            if alt <= 0:
                continue
            lit = sunlit(building, tree, alt, az)
            light[day, t.hour] = lit
            if t.hour in HOURS:
                tables[day, t.hour] = {
                    **fixed,
                    "lit": lit,
                    "lit_before": before,
                    "lit_past": past.copy(),
                    "lit_around": uniform_filter(lit, 5),
                    "altitude": alt,
                    "azimuth": az,
                    "air": row["temperature_2m"],
                    "humidity": row["relative_humidity_2m"],
                    "sun": row["shortwave_radiation"],
                }
            past += lit
            before = lit
    return tables, light


def read(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def load_tile(folder):
    with open(os.path.join(folder, "settings.json"), encoding="utf8") as f:
        s = json.load(f)
    box = s["area"]["bounds_left_bottom_right_top"]
    b, t = (read(os.path.join(folder, n + ".tif")) for n in ("dsm", "cdsm"))
    water = read(os.path.join(folder, "water.tif")) > 0
    e = int(EDGE_M / GRID_M)
    ground = np.zeros(b.shape, bool)
    ground[e:-e, e:-e] = True
    ground &= (b == 0) & ~water
    return b, t, ground, box, s["days"]["chosen"]


def reference(folder, days):
    """Hourly SOLWEIG results by (day, hour WIB): Tmrt and sunlit share."""
    tmrt, light = {}, {}
    for day in days:
        for kind, out in (("Tmrt", tmrt), ("shadows", light)):
            files = glob.glob(os.path.join(folder, "solweig", day, kind, "*_*D.tif"))
            for p in files:
                h = (int(os.path.basename(p).rsplit("_", 1)[-1][:2]) + 7) % 24
                out[day, h] = read(p)
    return tmrt, light


def frame(columns, keep):
    n = int(keep.sum())
    return pd.DataFrame(
        {
            k: v[keep] if isinstance(v, np.ndarray) else np.full(n, v, np.float32)
            for k, v in columns.items()
        }
    )


def fit(X, y, threads):
    import lightgbm as lgb

    return lgb.LGBMRegressor(**TREES, n_jobs=threads).fit(X, y)


def test(a):
    from concurrent.futures import ThreadPoolExecutor

    folders = sorted(glob.glob(os.path.join(a.work, "tile_*")))
    rng = np.random.default_rng(SEED)

    def tile(folder):
        b, t, ground, box, days = load_tile(folder)
        tables, light = predictors(b, t, days, box, a.weather)
        return folder, ground, days, tables, light, *reference(folder, days), t

    with ThreadPoolExecutor(8) as pool:
        data = list(pool.map(tile, folders))
    fold = rng.permutation(len(data)) % N_FOLDS
    train = []
    for _, ground, _, tables, _, tmrt, _, _ in data:
        X = pd.concat([frame(v, ground) for v in tables.values()], ignore_index=True)
        y = np.concatenate([tmrt[k][ground] for k in tables])
        i = rng.choice(len(y), min(len(y), ROWS_PER_TILE), replace=False)
        train.append((X.iloc[i], y[i]))
    rows = []
    for f in range(N_FOLDS):
        use = [train[i] for i in range(len(data)) if fold[i] != f]
        m = fit(pd.concat([x for x, _ in use]), np.concatenate([y for _, y in use]), 16)
        for i in np.flatnonzero(fold == f):
            folder, ground, days, tables, light, tmrt, ref, tree = data[i]
            shaded = (tree > 0)[ground]
            for day in days:
                est = {h: m.predict(frame(tables[day, h], ground)) for h in HOURS}
                noon = range(10, 16)
                p = np.mean([est[h] for h in noon], 0)
                q = np.mean([tmrt[day, h][ground] for h in noon], 0)
                s = np.sum([1 - light[day, h][ground] for h in noon], 0)
                r = np.sum([1 - ref[day, h][ground] for h in noon], 0)
                hourly = [np.abs(est[h] - tmrt[day, h][ground]).mean() for h in HOURS]
                rows.append(
                    {
                        "tile": os.path.basename(folder),
                        "fold": f,
                        "day": day,
                        "cells": int(ground.sum()),
                        "tmrt_mae_c": np.abs(p - q).mean(),
                        "tmrt_rmse_c": np.sqrt(((p - q) ** 2).mean()),
                        "tmrt_bias_c": (p - q).mean(),
                        "tmrt_spearman": pd.Series(p).corr(
                            pd.Series(q), method="spearman"
                        ),
                        "tmrt_mae_under_trees_c": np.abs(p - q)[shaded].mean(),
                        "tmrt_hourly_mae_c": np.mean(hourly),
                        "shade_mae_h": np.abs(s - r).mean(),
                        "constant_mae_c": np.abs(q - np.median(q)).mean(),
                    }
                )
    d = pd.DataFrame(rows)
    d.round(4).to_csv(stem(a) + "_substitute_tiles.csv", index=False)
    w = d.cells / d.cells.sum()
    total = {c: float((d[c] * w).sum()) for c in d.columns if c.endswith(("_c", "_h"))}
    print(json.dumps(total, indent=2))
    print(d.groupby("tile")[["tmrt_mae_c", "shade_mae_h"]].mean().round(3).to_string())
    m = fit(pd.concat([x for x, _ in train]), np.concatenate([y for _, y in train]), 16)
    os.makedirs(a.out_inference, exist_ok=True)
    m.booster_.save_model(os.path.join(a.out_inference, "tmrt_substitute_lightgbm.txt"))


def days(a):
    """Leave one day out, on every third tile: does it work on another clear day?"""
    rng, data, rows = np.random.default_rng(SEED), [], []
    for folder in sorted(glob.glob(os.path.join(a.work, "tile_*")))[::3]:
        b, t, ground, box, dates = load_tile(folder)
        tables, _ = predictors(b, t, dates, box, a.weather)
        data.append((ground, tables, reference(folder, dates)[0]))
    for day in dates:
        X, y = [], []
        for ground, tables, tmrt in data:
            for k in tables:
                if k[0] != day:
                    v = frame(tables[k], ground)
                    i = rng.choice(len(v), 2500, replace=False)
                    X.append(v.iloc[i])
                    y.append(tmrt[k][ground][i])
        m = fit(pd.concat(X), np.concatenate(y), 8)
        e = [
            np.mean(
                [
                    m.predict(frame(tables[day, h], ground)) - tmrt[day, h][ground]
                    for h in range(10, 16)
                ],
                0,
            )
            for ground, tables, tmrt in data
        ]
        e = np.concatenate(e)
        rows.append((day, len(data), np.abs(e).mean(), e.mean()))
    d = pd.DataFrame(rows, columns=["day_left_out", "tiles", "tmrt_mae_c", "bias_c"])
    d.round(3).to_csv(stem(a) + "_substitute_days.csv", index=False)
    print(d.round(3).to_string())


def figure(a):
    """SOLWEIG and the substitute on one tile that the substitute never saw."""
    from concurrent.futures import ThreadPoolExecutor

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    day, noon = MAIN_DAY, range(10, 16)
    folders = sorted(glob.glob(os.path.join(a.work, "tile_*")))

    def tile(folder):
        b, t, ground, box, days = load_tile(folder)
        tables, _ = predictors(b, t, days, box, a.weather)
        tmrt, _ = reference(folder, days)
        if os.path.basename(folder) == os.path.basename(a.tile):
            return tables, tmrt, ground, b
        rng, X, y = np.random.default_rng(SEED), [], []
        for k, v in tables.items():
            v = frame(v, ground)
            i = rng.choice(len(v), ROWS_PER_TILE // len(tables), replace=False)
            X.append(v.iloc[i])
            y.append(tmrt[k][ground][i])
        return pd.concat(X), np.concatenate(y)

    with ThreadPoolExecutor(6) as pool:
        data = list(pool.map(tile, folders))
    train = [d for d in data if len(d) == 2]
    tables, tmrt, ground, building = next(d for d in data if len(d) == 4)
    m = fit(pd.concat([x for x, _ in train]), np.concatenate([y for _, y in train]), 12)
    est, ref = (np.full(ground.shape, np.nan) for _ in range(2))
    est[ground] = np.mean([m.predict(frame(tables[day, h], ground)) for h in noon], 0)
    ref[ground] = np.mean([tmrt[day, h][ground] for h in noon], 0)
    e = int(EDGE_M / GRID_M)
    cut = np.s_[e:-e, e:-e]
    change = LinearSegmentedColormap.from_list("d", ["#2a78d6", "#f0efec", "#e34948"])
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.9), layout="constrained")
    lo, hi = np.nanquantile(ref, [0.01, 0.99])
    panels = (
        ("SOLWEIG", ref, "OrRd", lo, hi),
        ("Substitute", est, "OrRd", lo, hi),
        ("Substitute minus SOLWEIG", est - ref, change, -2, 2),
    )
    for k, (title, v, cmap, low, high) in zip(ax, panels, strict=True):
        k.set_facecolor("#b9b8b3")
        im = k.imshow(v[cut], cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
        k.set_title(title, loc="left", fontsize=11)
        k.set_xticks([])
        k.set_yticks([])
        k.spines[:].set_visible(False)
        fig.colorbar(im, ax=k, shrink=0.7, pad=0.01, label="°C")
    n = building.shape[0] * GRID_M - 2 * EDGE_M
    fig.suptitle(
        f"Mean radiant temperature, 10:00-15:00 WIB, {day}, {n:.0f} m x {n:.0f} m in "
        f"Bandung (grey: buildings)\nThis tile was not used for training. "
        f"Mean absolute difference {np.nanmean(np.abs(est - ref)):.2f} °C.",
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.savefig(stem(a) + "_substitute_map.png", dpi=150)


def timing(a):
    """Substitute on one tile and three days, one thread, best of three runs."""
    import lightgbm as lgb

    path = os.path.join(a.out_inference, "tmrt_substitute_lightgbm.txt")
    m = lgb.Booster(model_file=path)
    b, t, ground, box, days = load_tile(a.tile)
    out = {}
    for threads in (1, 16):
        best = np.inf
        for _ in range(3):
            t0 = time.time()
            tables, _ = predictors(b, t, days, box, a.weather)
            for v in tables.values():
                m.predict(frame(v, ground), num_threads=threads)
            best = min(best, time.time() - t0)
        out[f"substitute_seconds_{threads}_threads"] = round(best, 2)
    out["cells"], out["days"] = int(b.size), len(days)
    try:
        import psutil

        info = psutil.Process().memory_info()
        out["peak_memory_gb"] = round(getattr(info, "peak_wset", info.rss) / 1e9, 2)
    except ImportError:
        pass
    print(json.dumps(out))
    with open(os.path.join(a.work, "timing_substitute.json"), "w") as f:
        json.dump(out, f, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["tiles", "test", "days", "figure", "timing"])
    p.add_argument("--first-settings", help="settings file of the first version")
    p.add_argument("--gap-features", help="bandung_features.npz from Task 2")
    p.add_argument("--weather", help="hourly ERA5 CSV")
    p.add_argument("--tile", help="folder of one tile (figure, timing)")
    p.add_argument("--work", required=True)
    p.add_argument("--out-analyses", default=".")
    p.add_argument("--out-inference", default=".")
    p.add_argument("--stamp", default="YYMMDD")
    a = p.parse_args()
    globals()[a.stage](a)


if __name__ == "__main__":
    main()
