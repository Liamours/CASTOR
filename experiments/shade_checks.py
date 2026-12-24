"""Task 3 (shade_simulation), two open checks: new days, and the proposed trees.

``days``: does the fast substitute work on a day it was not trained on? SOLWEIG runs on
15 tiles for the clearest dry day of each month (June to September, 2018 to 2025).
Every test leaves out both a whole year and the tiles of one fold.

``planting``: SOLWEIG for the 2 km area with and without the 2,432 proposed trees. The
positions are unverified, so this is a simulation of a proposal.

Tmrt is the heat a standing person receives. It is not air temperature, and there is no
field measurement of it in Bandung.

    python experiments/shade_checks.py settings|days|planting --work DIR --weather CSV ...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import types
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

# pvlib must load before GDAL-linked libraries on Windows.
# isort: off
import shade_substitute as fast
import numpy as np
import pandas as pd

# isort: on

YEARS, MONTHS, CLOUD_MAX = range(2018, 2026), (6, 7, 8, 9), 20.0
NOON = range(10, 16)
NEAR_M = 10.0


def clear_days(path):
    """Clearest dry day per month, the rule recorded in the first settings file."""
    h = pd.read_csv(path, parse_dates=["time"]).set_index("time")
    h = h[h.index.year.isin(YEARS) & h.index.month.isin(MONTHS)]
    g = h.groupby(h.index.strftime("%Y-%m-%d"))
    d = pd.DataFrame({"rain": g.precipitation.sum(), "sun": -g.shortwave_radiation.sum()})
    noon = h.between_time("07:00", "16:00")
    d["cloud"] = noon.groupby(noon.index.strftime("%Y-%m-%d")).cloud_cover.mean()
    d = d[(d.rain == 0) & (d.cloud <= CLOUD_MAX)].sort_values(["cloud", "sun"])
    return sorted(d.groupby(d.index.str[:7]).head(1).index)


def settings(a):
    days = clear_days(a.weather)
    assert set(json.load(open(a.first_settings, encoding="utf8"))["days"]["chosen"]) <= set(days)
    d = {
        "recorded_before_results": True,
        "days": days,
        "day_rule": f"{MONTHS} of {YEARS[0]} to {YEARS[-1]}, no rain, clearest per month, mean cloud 07-16 WIB at most {CLOUD_MAX}%",
        "day_test": "leave out one year and one fold of tiles together; model settings and folds unchanged",
        "pass_bar": "MAE of mean Tmrt 10-15 WIB below 2 C on every day, and below 0.5 h for shade",
        "planting": "trees of planting_proposal_v2, crown radius 4 m, 10 m tall, trunk 25%, light through crown 3%",
        "model": fast.TREES,
        "seed": fast.SEED,
    }
    with open(fast.stem(a) + "_checks_settings.json", "w", encoding="utf8") as f:
        json.dump(d, f, indent=2)
    print(len(days), "days", days)


def sky_and_walls(folder, box, walls=True):
    from umep import skyviewfactor_algorithm as svf
    from umep import wall_heightaspect_algorithm as wall

    if walls:
        wall.generate_wall_hts(folder + "/dsm.tif", box, folder + "/walls", wall_limit=1)
    svf.generate_svf(folder + "/dsm.tif", box, folder + "/svf", cdsm_path=folder + "/cdsm.tif", trans_veg_perc=3, trunk_ratio_perc=25)


def solweig(folder, days, weather):
    """Hourly Tmrt (07-17) and shade hours (10-15) of each day, kept as one file per day."""
    import shade_simulation as slow

    s = json.load(open(folder + "/settings.json", encoding="utf8"))
    for day in days:
        out = f"{folder}/{day}.npz"
        if os.path.exists(out):
            continue
        s["days"] = {"chosen": [day]}
        path = f"{folder}/settings_run.json"
        with open(path, "w") as f:
            json.dump(s, f)
        slow.run(types.SimpleNamespace(settings=path, era5_csv=weather, work=folder, hours=(4, 19)))
        tmrt, light = fast.reference(folder, [day])
        np.savez(out, tmrt=np.stack([tmrt[day, h] for h in fast.HOURS]), shade=sum(1 - light[day, h] for h in NOON))
        shutil.rmtree(f"{folder}/solweig")


def tile_job(folder, days, weather):
    box = json.load(open(folder + "/settings.json"))["area"]["bounds_left_bottom_right_top"]
    if not os.path.exists(folder + "/svf/svfs.zip"):
        sky_and_walls(folder, box)
    solweig(folder, days, weather)
    b, t, ground, box, _ = fast.load_tile(folder)
    tables, light = fast.predictors(b, t, days, box, weather)
    X, y, day = [], [], []
    rng = np.random.default_rng([fast.SEED, int(folder[-2:])])
    n = fast.ROWS_PER_TILE // (len(days) * len(fast.HOURS)) * 2
    for d in days:
        ref = np.load(f"{folder}/{d}.npz")
        for i, h in enumerate(fast.HOURS):
            pick = rng.choice(int(ground.sum()), n, replace=False)
            X.append(fast.frame(tables[d, h], ground).iloc[pick])
            y.append(ref["tmrt"][i][ground][pick])
            day += [d] * n
    return folder, pd.concat(X, ignore_index=True), np.concatenate(y), np.array(day)


def days(a):
    list_ = clear_days(a.weather)
    folders = sorted(glob.glob(a.work + "/tile_??"))
    assert len(folders) == fast.N_TILES
    with ProcessPoolExecutor(a.jobs, get_context("spawn")) as pool:
        data = list(pool.map(tile_job, folders, [list_] * len(folders), [a.weather] * len(folders)))
    fold = np.random.default_rng(fast.SEED).permutation(len(data)) % fast.N_FOLDS
    models = {}
    for f in range(fast.N_FOLDS):
        for year in sorted({d[:4] for d in list_}):
            keep = [(X[~np.char.startswith(d, year)], y[~np.char.startswith(d, year)]) for (_, X, y, d), g in zip(data, fold) if g != f]
            models[f, year] = fast.fit(pd.concat([x for x, _ in keep]), np.concatenate([y for _, y in keep]), a.jobs)
    rows = []
    for (folder, *_), f in zip(data, fold):
        b, t, ground, box, _ = fast.load_tile(folder)
        for day in list_:
            tables, light = fast.predictors(b, t, [day], box, a.weather)
            ref = np.load(f"{folder}/{day}.npz")
            est = np.mean([models[f, day[:4]].predict(fast.frame(tables[day, h], ground)) for h in NOON], 0)
            q = ref["tmrt"][[list(fast.HOURS).index(h) for h in NOON]].mean(0)[ground]
            s = sum(1 - light[day, h] for h in NOON)[ground]
            rows.append({"tile": os.path.basename(folder), "fold": f, "day": day, "cells": int(ground.sum()), "tmrt_mae_c": np.abs(est - q).mean(), "tmrt_bias_c": (est - q).mean(), "shade_mae_h": np.abs(s - ref["shade"][ground]).mean(), "tmrt_spearman": pd.Series(est).corr(pd.Series(q), method="spearman"), "constant_mae_c": np.abs(q - np.median(q)).mean()})
    d = pd.DataFrame(rows)
    d.round(4).to_csv(fast.stem(a) + "_new_days_tiles.csv", index=False)
    m = d.groupby("day")[["tmrt_mae_c", "tmrt_bias_c", "shade_mae_h", "tmrt_spearman", "constant_mae_c"]].mean()
    m["worst_tile_c"] = d.groupby("day").tmrt_mae_c.max()
    m.round(4).to_csv(fast.stem(a) + "_new_days.csv")
    print(m.round(3).to_string())
    print("mean", m.mean().round(3).to_dict(), "worst day", m.tmrt_mae_c.max(), "days that pass", int((m.tmrt_mae_c < 2).sum()), "of", len(m))
    final = fast.fit(pd.concat([x for _, x, _, _ in data]), np.concatenate([y for _, _, y, _ in data]), a.jobs)
    os.makedirs(a.out_inference, exist_ok=True)
    final.booster_.save_model(a.out_inference + f"/tmrt_substitute_{len(list_)}days_lightgbm.txt")


def crowns(shape, transform, x, y, radius):
    """Cells whose centre lies within ``radius`` of a tree."""
    from scipy.spatial import cKDTree

    r, c = np.indices(shape)
    cx, cy = transform.c + (c + 0.5) * transform.a, transform.f + (r + 0.5) * transform.e
    near = cKDTree(np.column_stack([x, y])).query(np.column_stack([cx.ravel(), cy.ravel()]))[0]
    return near.reshape(shape) <= radius


def planting(a):
    import geopandas as gpd
    import lightgbm as lgb
    import rasterio
    import shade_simulation as slow

    first = json.load(open(a.first_settings, encoding="utf8"))
    box, dates = first["area"]["bounds_left_bottom_right_top"], first["days"]["chosen"]
    now, new = a.work + "/area_now", a.work + "/area_new"
    for d in (now, new):
        os.makedirs(d, exist_ok=True)
        with open(d + "/settings.json", "w") as f:
            json.dump({"area": first["area"], "days": first["days"]}, f)
    slow.prepare(types.SimpleNamespace(settings=now + "/settings.json", work=now, buildings=a.buildings, canopy_dir=a.canopy_dir, worldcover=a.worldcover))
    trees = gpd.read_file(a.trees).to_crs("EPSG:32748")
    for n in ("dsm.tif", "water.tif", "building.tif"):
        shutil.copy(f"{now}/{n}", new)
    shutil.copytree(now + "/walls", new + "/walls", dirs_exist_ok=True)
    with rasterio.open(now + "/cdsm.tif") as src:
        old, prof, tr = src.read(1), src.profile, src.transform
    crown = crowns(old.shape, tr, trees.geometry.x, trees.geometry.y, slow.TREE_CROWN_M / 2)
    built = fast.read(now + "/building.tif") > 0
    slow.write(new + "/cdsm.tif", np.where(crown & ~built, np.maximum(old, slow.TREE_HEIGHT_M), old), prof)
    sky_and_walls(new, box, walls=False)
    with ProcessPoolExecutor(2, get_context("spawn")) as pool:
        list(pool.map(solweig, (now, new), (dates, dates), (a.weather, a.weather)))
    booster = lgb.Booster(model_file=glob.glob(a.out_inference + "/tmrt_substitute_*days_lightgbm.txt")[0])
    b, t0, ground, _, _ = fast.load_tile(now)
    t1 = fast.read(new + "/cdsm.tif")
    near = crowns(old.shape, tr, trees.geometry.x, trees.geometry.y, NEAR_M)
    zones = {"under the new crowns": ground & (t1 > t0), "within 10 m of a new tree": ground & near, "all ground in the area": ground}
    i, rows = [list(fast.HOURS).index(h) for h in NOON], []
    for day in dates:
        z = [np.load(f"{d}/{day}.npz") for d in (now, new)]
        dt, ds = z[1]["tmrt"][i].mean(0) - z[0]["tmrt"][i].mean(0), z[1]["shade"] - z[0]["shade"]
        est = []
        for t in (t0, t1):
            tables, _ = fast.predictors(b, t, [day], box, a.weather)
            est.append(np.mean([booster.predict(fast.frame(tables[day, h], ground)) for h in NOON], 0))
        de = np.full(ground.shape, np.nan)
        de[ground] = est[1] - est[0]
        old_map = fast.read(f"{a.out_inference}/tmrt_mean_10_15_c_{day}.tif")
        same = np.nanmax(np.abs(old_map - z[0]["tmrt"][i].mean(0)))
        for name, m in zones.items():
            rows.append({"day": day, "zone": name, "cells": int(m.sum()), "tmrt_now_c": z[0]["tmrt"][i].mean(0)[m].mean(), "tmrt_change_c": dt[m].mean(), "shade_now_h": z[0]["shade"][m].mean(), "shade_change_h": ds[m].mean(), "substitute_change_c": de[m].mean(), "substitute_mae_of_change_c": np.abs(de - dt)[m].mean(), "largest_difference_from_first_map_c": same})
        if day == fast.MAIN_DAY:
            for n, v in (("tmrt_change", dt), ("shade_hours_change", ds)):
                slow.write(f"{a.out_inference}/planting_v2_{n}_10_15_{day}.tif", np.where(ground, v, np.nan), dict(prof, nodata=np.nan))
    d = pd.DataFrame(rows)
    d.round(4).to_csv(fast.stem(a) + "_planting.csv", index=False)
    print(len(trees), "trees, crown cells", int((t1 > t0).sum()))
    print(d.round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["settings", "days", "planting"])
    p.add_argument("--first-settings", required=True)
    p.add_argument("--weather", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--trees", help="planting_proposal_v2_trees.geojson")
    p.add_argument("--buildings")
    p.add_argument("--canopy-dir")
    p.add_argument("--worldcover")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--out-analyses", default=".")
    p.add_argument("--out-inference", default=".")
    p.add_argument("--stamp", default="YYMMDD")
    a = p.parse_args()
    globals()[a.stage](a)


if __name__ == "__main__":
    main()
