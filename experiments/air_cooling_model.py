"""Task 4 (air_cooling_scenarios), second version: cooling per project type.

Baseline: InVEST Urban Cooling, tuned on the training blocks. Our model predicts
the measured afternoon air temperature from elevation, position and the land cover
that projects change (trees, grass, buildings, built-up ground). Signs are fixed:
more trees or grass can never make the air warmer in the model. Both are tested on
the same 1 km blocks left out of training.

InVEST results are reported as an index only. Our model gives degrees Celsius, but
the measurements test differences between places, not a change after planting.

    python experiments/air_cooling_model.py settings|inputs|invest|test ...
    python experiments/air_cooling_model.py projects --city bandung ...
    python experiments/air_cooling_model.py cooling|sensitivity|figure ...
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.features import rasterize
from scipy.signal import fftconvolve

sys.path.insert(0, os.path.dirname(__file__))

import air_cooling_scenarios as first  # noqa: E402
import castor_plan as plan  # noqa: E402
from air_temperature_model import (  # noqa: E402
    BLOCK_M,
    N_BOOT,
    N_OUTER,
    SCALES,
    fit_gp,
    learners,
    score,
    smooth,
)
from castor_model.evaluation.splits import (  # noqa: E402
    assign_spatial_block_ids,
    make_spatial_group_kfold,
)
from surface_temperature_gaps import building_features  # noqa: E402

TASK = "air_cooling_scenarios"
SEED = 20261223
BUDGET = 50e9
RADII, DISTANCES = (250, 500, 1000, 2000), (100, 450)
COOLER = ("canopy", "wc_30")
WARMER = ("wc_50", "bld_presence")
FIXED = ("elevation_m", "wc_80", "wc_40", "bld_height_m")
REFITS, JOBS = 100, 4
# Smoothing leaves values like -1e-9 where a share is 0, and a tree can split there.
DIGITS = 4
# Crown area (m2) and share of trees alive, by year. Crown areas are assumptions.
CROWN = {5: (4.0, 9.0, 16.0), 10: (10.0, 20.0, 35.0)}
ALIVE = {5: 0.696, 10: 0.573}
STATION = {"name": "Husein Sastranegara", "lat": -6.900625, "lon": 107.576294}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def stem(a):
    return os.path.join(a.out_analyses, f"{TASK}-{a.stamp}")


def save_json(path, d):
    with open(path, "w", encoding="utf8") as f:
        json.dump(d, f, indent=2, default=float, ensure_ascii=False)


def settings(a):
    import lightgbm
    import sklearn

    d = {
        "task": TASK,
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recorded_before_results": True,
        "note": "Second version, after issue #1 was rewritten on 23 December 2026. The "
        "first InVEST test (median R2 0.29 over 100 splits) was already known.",
        "measurements": "Heat Watch Bandung, afternoon of 31 July 2022, 30 m pixels",
        "test": f"{N_OUTER} folds of 1 km blocks, the folds of Task 1",
        "invest": {
            "tuned_on_training_blocks": {
                "air_mixing_radius_m": RADII,
                "green_area_cooling_distance_m": DISTANCES,
            },
            "fit": "reference temperature and heat island size, least squares",
        },
        "invest_elevation": "InVEST plus a linear effect of elevation (exploratory)",
        "ours": {
            "changed_by_projects": [*COOLER, *WARMER],
            "fixed": FIXED,
            "scales": list(SCALES),
            "form": "mean of a sign-constrained linear model and a sign-constrained "
            "LightGBM, plus a Gaussian process on position for what is left",
            "used_for_projects": "the same model without position, scored as "
            "ours_no_position",
        },
        "independent_check": "airport station record of the same afternoon",
        "projects": f"what Rp {BUDGET / 1e9:g} billion buys of each type at the prices "
        "of Task 6, placed on unverified candidate sites",
        "crown_area_m2_low_middle_high": CROWN,
        "share_alive": ALIVE,
        "low_high": f"5th and 95th percentile of {REFITS} refits on resampled blocks, "
        "with the low and high crown area",
        "pass_bar": "RMSE below InVEST and Spearman above InVEST, 95% interval of the "
        "difference excludes 0",
        "seed": SEED,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "natcap.invest": "3.21.0",
        },
    }
    save_json(stem(a) + "_settings.json", d)


# ---------------------------------------------------------------- InVEST values

FAO = "Allen et al. 1998, FAO-56, Table 12 (fao.org/3/x0490e)"
GUIDE = "InVEST user guide, Urban Cooling"


def inputs(a):
    """Every InVEST input value for Bandung with its source."""
    t = first.biophysical_table(a.first_work, "bandung").set_index("lucode")
    names = {
        10: "tree cover",
        20: "shrubland",
        30: "grassland",
        40: "cropland",
        50: "built-up",
        60: "bare ground",
        80: "water",
        90: "wetland",
        95: "mangrove",
        110: "new street trees",
        120: "paving replaced",
        130: "green roof",
    }
    kc = {
        10: f"{FAO}: palm and rubber trees, mid-season",
        20: f"{FAO}: warm-season turf grass; closest row, no shrub row exists",
        30: f"{FAO}: warm-season turf grass, mid-season",
        40: f"{FAO}: rice, mid-season",
        50: "ASSUMPTION: FAO-56 has no value for sealed ground",
        60: "ASSUMPTION: no FAO-56 value",
        80: f"{FAO}: open water in the tropics",
        90: f"{FAO}: wetland, short vegetation",
        95: f"{FAO}: as tree cover, no mangrove row",
        110: "same as tree cover",
        120: "ASSUMPTION: half trees, half grass",
        130: "Chow et al. 2021, 10.3390/w13121669: sedum in pots, range 0.37-0.64",
    }
    rows = []
    for c, r in t.iterrows():
        rows += [
            (names[c], "shade", r.shade, "measured: share under canopy of 2 m or more"),
            (names[c], "Kc", r.kc, kc[c]),
            (names[c], "albedo", r.albedo, "measured: Landsat median, Liang 2001"),
        ]
    rows += [
        ("model", "weight shade", 0.6, f"{GUIDE}, after Zardo et al. 2017"),
        ("model", "weight albedo", 0.2, GUIDE),
        ("model", "weight evapotranspiration", 0.2, GUIDE),
        ("model", "cooling distance (m)", 450, f"{GUIDE}: 450 without local studies"),
        ("model", "cooling distance (m)", 100, "default of the software"),
        ("model", "air mixing radius (m)", 500, f"{GUIDE}: 500 to 600 to start"),
    ]
    d = pd.DataFrame(rows, columns=["class", "input", "value", "source"])
    d.round(4).to_csv(stem(a) + "_inputs.csv", index=False)
    print(len(d), "input values,", d.source.str.contains("ASSUMPTION").sum(), "assumed")


def invest(a):
    """InVEST air term (reference 0, heat island 1) at every measured pixel."""
    from pyproj import Transformer

    first.COOL_DIST = float(a.distance)
    work = os.path.join(a.first_work, "bandung")
    r = first.run_invest(
        work,
        f"v2_d{a.distance}_r{a.radius}",
        os.path.join(work, "lulc_current.tif"),
        first.biophysical_table(a.first_work, "bandung"),
        4.19,
        a.radius,
        0.0,
        1.0,
    )
    t = pd.read_csv(a.survey_pixels)
    to = Transformer.from_crs("EPSG:32648", "EPSG:32748", always_xy=True)
    x, y = to.transform(t.x.to_numpy(), t.y.to_numpy())
    with rasterio.open(first.find(r["workspace"], "T_air")) as src:
        v = np.array([q[0] for q in src.sample(zip(x, y))], float)
    os.makedirs(a.work, exist_ok=True)
    path = os.path.join(a.work, f"invest_d{a.distance}_r{a.radius}.npy")
    np.save(path, v)
    log(f"InVEST distance {a.distance} radius {a.radius}: {r['runtime_s']} s")


# ---------------------------------------------------------------- our model


def columns():
    """Column names and the window of each in pixels."""
    names = (*COOLER, *WARMER, *FIXED)
    return {f"{n}_{s}": k for n in names for s, k in SCALES.items()}


def signs(cols):
    out = []
    for c in cols:
        n = c.rsplit("_", 1)[0]
        out.append(-1 if n in COOLER else 1 if n in WARMER else 0)
    return np.array(out)


class Cooling:
    """Air temperature from land cover with fixed signs, elevation and position."""

    def __init__(self, seed=SEED, position=True):
        self.seed, self.position = seed, position

    def _design(self, X):
        z = (X.to_numpy(float) - self.mu) / self.sd
        free = z[:, self.sign == 0]
        # Free columns enter twice so that non-negative weights can take any sign.
        return np.column_stack(
            [z[:, self.sign != 0] * self.sign[self.sign != 0], free, -free]
        )

    def fit(self, X, xy, y):
        import lightgbm as lgb
        from sklearn.linear_model import Ridge

        self.sign = signs(X.columns)
        self.mu, sd = X.to_numpy(float).mean(0), X.to_numpy(float).std(0)
        self.sd = np.where(sd > 1e-3, sd, np.inf)
        self.line = Ridge(alpha=0.1 * len(y), positive=True, max_iter=2000)
        self.line.fit(self._design(X), y)
        self.tree = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=40,
            colsample_bytree=0.5,
            subsample=0.7,
            subsample_freq=1,
            monotone_constraints=self.sign.tolist(),
            random_state=self.seed,
            n_jobs=4,
            verbose=-1,
        ).fit(X, y)
        if self.position:
            gp = learners(self.seed)["position"]
            left = y - self.cover(X)
            self.gp = fit_gp(gp, xy, left, np.random.default_rng(self.seed))
        return self

    def cover(self, X):
        return (self.line.predict(self._design(X)) + self.tree.predict(X)) / 2

    def predict(self, X, xy):
        out = self.cover(X)
        if self.position:
            parts = np.array_split(xy, len(xy) // 10_000 + 1)
            out = out + np.concatenate([self.gp.predict(p) for p in parts])
        return out


def load(a):
    """Map features of this task, from the 30 m layers of Task 1.

    Task 1 now names canopy cover ``canopy_share_2m`` and measures building height
    in another way, so the height comes from the building file.
    """
    z = np.load(a.features)
    names = list(map(str, z["names"]))
    grid = {
        "height": z["mask"].shape[0],
        "width": z["mask"].shape[1],
        "transform": Affine(*z["transform"]),
        "crs": CRS.from_wkt(str(z["crs"])),
    }
    height = building_features(a.buildings, grid)["bld_height_m"]
    layers = {
        n: z["X"][names.index({"canopy": "canopy_share_2m"}.get(n, n) + "_30m")]
        for n in (*COOLER, *WARMER, *FIXED)
        if n != "bld_height_m"
    } | {"bld_height_m": height}
    X = np.stack([smooth(layers[c.rsplit("_", 1)[0]], k) for c, k in columns().items()])
    kept = {k: z[k] for k in ("mask", "transform", "crs")}
    return {"X": X, "names": np.array(list(columns())), **kept}


def survey(a):
    z = load(a)
    t = pd.read_csv(a.survey_pixels)
    X = pd.DataFrame(z["X"][:, t.row, t.col].T, columns=z["names"])[list(columns())]
    X = X.astype(float).round(DIGITS)
    ok = X.notna().all(axis=1).to_numpy()
    for d in DISTANCES:
        for r in RADII:
            t[f"d{d}_r{r}"] = np.load(os.path.join(a.work, f"invest_d{d}_r{r}.npy"))
    t["elevation"] = X["elevation_m_30m"]
    return X[ok].reset_index(drop=True), t[ok].reset_index(drop=True), z


def test(a):
    X, t, _ = survey(a)
    y, xy = t.air_temp_c.to_numpy(), t[["x", "y"]].to_numpy() / 1000
    blocks = np.asarray(assign_spatial_block_ids(t.x, t.y, block_size_m=BLOCK_M))
    runs = [f"d{d}_r{r}" for d in DISTANCES for r in RADII]
    # The °C values per project use the model without position, so it is scored too.
    names = ("constant", "invest", "invest_elevation", "ours", "ours_no_position")
    pred = {m: np.full(len(y), np.nan) for m in names}
    chosen = []

    def line(cols, tr, te):
        A = np.column_stack([np.ones(len(y)), t[cols].to_numpy()])
        w = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
        return A[te] @ w, float(np.mean((A[tr] @ w - y[tr]) ** 2)), w

    for k, (tr, te) in enumerate(make_spatial_group_kfold(blocks, n_splits=N_OUTER)):
        pred["constant"][te] = y[tr].mean()
        fits = {r: line([r], tr, te) for r in runs}
        good = {r: v for r, v in fits.items() if v[2][1] > 0} or fits
        best = min(good, key=lambda r: good[r][1])
        chosen.append(best)
        pred["invest"][te] = good[best][0]
        pred["invest_elevation"][te] = line([best, "elevation"], tr, te)[0]
        pred["ours"][te] = (
            Cooling().fit(X.iloc[tr], xy[tr], y[tr]).predict(X.iloc[te], xy[te])
        )
        cover = Cooling(position=False).fit(X.iloc[tr], xy[tr], y[tr])
        pred["ours_no_position"][te] = cover.predict(X.iloc[te], xy[te])
        log(f"fold {k + 1}: InVEST {best}")
    rng = np.random.default_rng(SEED)
    groups = [g.to_numpy() for _, g in pd.Series(np.arange(len(y))).groupby(blocks)]
    draws = [
        np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for _ in range(N_BOOT)
    ]
    boot = {
        m: pd.DataFrame([score(y[i], p[i]) for i in draws]) for m, p in pred.items()
    }
    rows = []
    for m, p in pred.items():
        r = {"method": m, "pixels": len(y), "blocks": len(groups), **score(y, p)}
        r["r2"] = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        for best, end in (("ours", ""), ("ours_no_position", "_no_position")):
            if m.startswith("ours"):
                continue
            cut = 1 - boot[best].rmse / boot[m].rmse
            gain = boot[best].spearman - boot[m].spearman
            top = score(y, pred[best])
            r[f"{best}_rmse_reduction"] = 1 - top["rmse"] / r["rmse"]
            r[f"reduction_low{end}"] = cut.quantile(0.025)
            r[f"reduction_high{end}"] = cut.quantile(0.975)
            r[f"{best}_spearman_gain"] = top["spearman"] - r["spearman"]
            r[f"gain_low{end}"] = gain.quantile(0.025)
            r[f"gain_high{end}"] = gain.quantile(0.975)
        rows.append(r)
    d = pd.DataFrame(rows)
    d.round(4).to_csv(stem(a) + "_scores.csv", index=False)
    print(d.round(3).T.to_string())
    print("InVEST settings chosen:", pd.Series(chosen).value_counts().to_dict())
    station(a, X, t, xy, y)


def station(a, X, t, xy, y):
    """Our prediction at the airport against the station record of that afternoon."""
    from pyproj import Transformer

    d = pd.read_csv(a.station, low_memory=False)
    d = d[d.DATE.isin(["2022-07-31T06:00:00", "2022-07-31T09:00:00"])]
    measured = d.TMP.str.split(",").str[0].astype(float) / 10
    z = load(a)
    tr = Affine(*z["transform"])
    to = Transformer.from_crs("EPSG:4326", "EPSG:32648", always_xy=True)
    x0, y0 = to.transform(STATION["lon"], STATION["lat"])
    col, row = (int(v) for v in ~tr * (x0, y0))
    Xs = pd.DataFrame(z["X"][:, row, col][None], columns=z["names"])[list(columns())]
    Xs = Xs.astype(float).round(DIGITS)
    p = float(Cooling().fit(X, xy, y).predict(Xs, np.array([[x0, y0]]) / 1000)[0])
    near = np.hypot(t.x - x0, t.y - y0)
    out = {
        "station": STATION["name"],
        "station_13_wib_c": float(measured.iloc[0]),
        "station_16_wib_c": float(measured.iloc[1]),
        "our_afternoon_prediction_c": p,
        "nearest_survey_pixel_m": float(near.min()),
        "mean_of_survey_within_1km_c": float(y[near < 1000].mean())
        if (near < 1000).any()
        else None,
    }
    save_json(stem(a) + "_station_check.json", out)
    print(out)


# ---------------------------------------------------------------- projects


def spread(geom, n, rng):
    """``n`` points along a line or inside a polygon."""
    import shapely

    if geom.geom_type.endswith("LineString"):
        where = (np.arange(n) + 0.5) / n * geom.length
        p = shapely.line_interpolate_point(shapely.line_merge(geom), where)
        return shapely.get_x(p), shapely.get_y(p)
    x0, y0, x1, y1 = geom.bounds
    x, y = np.empty(0), np.empty(0)
    for _ in range(50):
        u, v = rng.uniform(x0, x1, 4 * n), rng.uniform(y0, y1, 4 * n)
        ok = shapely.contains_xy(geom, u, v)
        x, y = np.r_[x, u[ok]], np.r_[y, v[ok]]
        if len(x) >= n:
            break
    return x[:n], y[:n]


def projects(a):
    """Points for what the budget buys of each project type in one city."""
    import pyogrio

    rng = np.random.default_rng(SEED)
    with open(a.config, encoding="utf8") as f:
        config = json.load(f)
    sites = plan.load_sites(a.candidates, config)
    o = plan.options(sites, plan.case(config))
    pbf = a.osm.format(city=a.city)
    crs = f"EPSG:{first.UTM[a.city]}"
    lines = pyogrio.read_dataframe(pbf, layer="lines", columns=["osm_id"])
    polys = pyogrio.read_dataframe(
        pbf, layer="multipolygons", columns=["osm_id", "osm_way_id"]
    )
    shape = {"w" + i: g for i, g in zip(lines.osm_id, lines.to_crs(crs).geometry)}
    p = polys.to_crs(crs)
    shape |= {"r" + i: g for i, g in zip(p.osm_id, p.geometry) if isinstance(i, str)}
    shape |= {
        "w" + i: g for i, g in zip(p.osm_way_id, p.geometry) if isinstance(i, str)
    }
    out, info = [], []
    for t in plan.TYPES:
        s = o[o.type == t].reset_index(drop=True)
        # Within one type, cooling and carbon order the sites alike, unless residents count.
        value = plan.unit_value(o, 0.5)[(o.type == t).to_numpy()]
        q, _ = plan.allocate(s, value, BUDGET)
        lost = 0
        for i in np.flatnonzero(q):
            g = shape.get(sites.osm_id[s.site[i]])
            if g is None:
                lost += 1
                continue
            unit = 1 if t == "street_trees" else 25
            n = max(1, round(q[i] / unit))
            x, y = spread(g, n, rng)
            if len(x):
                amount = q[i] / len(x)
                out.append(pd.DataFrame({"type": t, "x": x, "y": y, "amount": amount}))
        info.append(
            {
                "city": a.city,
                "project_type": t,
                "sites": int((q > 0).sum()),
                "quantity": int(q.sum()),
                "unit": config["units"][t],
                "cost_bn_rp": plan.spend(s, q) / 1e9,
                "sites_without_shape": lost,
            }
        )
    d = pd.concat(out, ignore_index=True)
    d.to_pickle(os.path.join(a.work, f"projects_{a.city}.pkl"))
    pd.DataFrame(info).to_csv(
        os.path.join(a.work, f"projects_{a.city}.csv"), index=False
    )
    print(pd.DataFrame(info).to_string())


def changed(z, points, kind, area):
    """Model columns after projects. ``area`` is m2 of new cover per unit."""
    from pyproj import Transformer

    names = list(map(str, z["names"]))
    tr = Affine(*z["transform"])
    p = points[points.type == kind]
    to = Transformer.from_crs("EPSG:32748", "EPSG:32648", always_xy=True)
    x, y = to.transform(p.x.to_numpy(), p.y.to_numpy())
    col = np.floor((x - tr.c) / tr.a).astype(int)
    row = np.floor((y - tr.f) / tr.e).astype(int)
    base = {n: z["X"][names.index(f"{n}_30m")] for n in ("canopy", "wc_30", "wc_50")}
    new = np.zeros(base["canopy"].shape)
    np.add.at(new, (row, col), p.amount.to_numpy() * area / 900)
    if kind == "street_trees":
        layer = {"canopy": np.minimum(base["canopy"] + new, 1)}
    else:
        new = np.minimum(new, base["wc_50"])
        layer = {"wc_30": base["wc_30"] + new, "wc_50": base["wc_50"] - new}
    return {
        f"{n}_{s}": np.round(smooth(v, k).astype(float), DIGITS)
        for n, v in layer.items()
        for s, k in SCALES.items()
    }


def district_labels(a, shape, transform, crs, city="bandung"):
    import geopandas as gpd

    d = gpd.read_file(os.path.join(a.first_work, city, "districts.gpkg")).to_crs(crs)
    lab = rasterize(
        ((g, i + 1) for i, g in enumerate(d.geometry)),
        out_shape=shape,
        transform=transform,
        dtype="int32",
    )
    return d.adm3_name.to_numpy(), lab


def cooling(a):
    """Change in afternoon air temperature per district, with low and high."""
    X, t, z = survey(a)
    y, xy = t.air_temp_c.to_numpy(), t[["x", "y"]].to_numpy() / 1000
    blocks = np.asarray(assign_spatial_block_ids(t.x, t.y, block_size_m=BLOCK_M))
    points = pd.read_pickle(os.path.join(a.work, "projects_bandung.pkl"))
    info = pd.read_csv(os.path.join(a.work, "projects_bandung.csv"))
    names, lab = district_labels(
        a, z["mask"].shape, Affine(*z["transform"]), str(z["crs"])
    )
    keep = np.flatnonzero(((lab > 0) & z["mask"]).ravel())
    zone = lab.ravel()[keep]
    cols = list(columns())
    full = z["X"].reshape(len(z["names"]), -1)
    pick = [list(map(str, z["names"])).index(c) for c in cols]
    now = pd.DataFrame(full[pick][:, keep].T, columns=cols, dtype=float)
    now = now.round(DIGITS)
    cases = [
        (kind, year, size)
        for kind in ("street_trees", "depave_parking")
        for year in (CROWN if kind == "street_trees" else (10,))
        for size in range(3 if kind == "street_trees" else 1)
    ]
    after = {}
    for kind, year, size in cases:
        area = CROWN[year][size] * ALIVE[year] if kind == "street_trees" else 1.0
        new = changed(z, points, kind, area)
        after[kind, year, size] = now.assign(
            **{c: v.ravel()[keep] for c, v in new.items()}
        )
    size = np.bincount(zone, minlength=len(names) + 1)[1:]
    ids = np.unique(blocks)
    where = {b: np.flatnonzero(blocks == b) for b in ids}
    trees = ("street_trees", 10, 1)

    def refit(n):
        rng = np.random.default_rng(SEED + n)
        i = np.concatenate([where[b] for b in rng.choice(ids, len(ids))])
        m = Cooling(seed=SEED + n, position=False).fit(X.iloc[i], xy[i], y[i])
        base, out = m.cover(now), {}
        for k in cases:
            change = m.cover(after[k]) - base
            assert change.max() < 1e-9, "a project cannot warm a cell"
            out[k] = np.bincount(zone, change, len(names) + 1)[1:] / size
            if k == trees:
                cells = change
        return out, cells

    with ThreadPoolExecutor(JOBS) as pool:
        done = list(pool.map(refit, range(1, REFITS + 1)))
    effect = {k: np.array([d[k] for d, _ in done]) for k in cases}
    g = np.full(z["mask"].size, np.nan, np.float32)
    g[keep] = np.mean([v for _, v in done], axis=0)
    write(a, "air_temp_change_street_trees_year10_c.tif", g, z)
    rows = []
    for kind, year in dict.fromkeys((k, y_) for k, y_, _ in cases):
        n = 3 if kind == "street_trees" else 1
        e = [effect[kind, year, s] for s in range(n)]
        small, middle, large = e[0], e[n // 2], e[-1]
        amount = info[info.project_type == kind].quantity.iloc[0]
        city = [(v * size).sum(1) / size.sum() for v in (small, middle, large)]
        table = [("Kota Bandung", *city, size.sum())]
        table += [
            (d, small[:, i], middle[:, i], large[:, i], size[i])
            for i, d in enumerate(names)
        ]
        for d, s, m, g, cells in table:
            rows.append(
                {
                    "project_type": kind,
                    "year": year,
                    "district": d,
                    "city_quantity": amount,
                    "change_c": m.mean(),
                    "smallest_change_c": np.quantile(s, 0.95),
                    "largest_change_c": np.quantile(g, 0.05),
                    "middle_size_low_c": np.quantile(m, 0.95),
                    "middle_size_high_c": np.quantile(m, 0.05),
                    "crown_low_c": s.mean(),
                    "crown_high_c": g.mean(),
                    "degree_hectares_per_1000_units": m.mean()
                    * cells
                    * 0.09
                    / (amount / 1000)
                    if d == "Kota Bandung"
                    else np.nan,
                }
            )
    d = pd.DataFrame(rows)
    d.round(6).to_csv(stem(a) + "_districts_c.csv", index=False)
    print(d[d.district == "Kota Bandung"].round(5).T.to_string())


def write(a, name, g, z):
    os.makedirs(os.path.join(a.out_inference, "bandung"), exist_ok=True)
    with rasterio.open(
        os.path.join(a.out_inference, "bandung", name),
        "w",
        driver="GTiff",
        height=z["mask"].shape[0],
        width=z["mask"].shape[1],
        count=1,
        dtype="float32",
        crs=CRS.from_wkt(str(z["crs"])),
        transform=Affine(*z["transform"]),
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(g.reshape(z["mask"].shape), 1)


# ---------------------------------------------------------------- index


def heat_index(lulc, table, weights=(0.6, 0.2, 0.2), distance=100.0):
    """InVEST heat mitigation index (0 to 1) on a 10 m grid, as in InVEST 3.21."""
    t = table.set_index("lucode")
    look = np.zeros((4, 256))
    for c, r in t.iterrows():
        look[:, int(c)] = (r.shade, r.albedo, r.kc, r.green_area)
    shade, albedo, et, green = (v[lulc] for v in look)
    cc = weights[0] * shade + weights[1] * albedo + weights[2] * et
    cell = first.CELL
    k = int(np.ceil(distance / cell))
    yy, xx = np.mgrid[-k : k + 1, -k : k + 1]
    disk = (np.hypot(yy, xx) <= distance / cell).astype(float)
    area = fftconvolve(green, disk, mode="same") * cell**2
    k = int(np.ceil(5 * distance / cell))
    yy, xx = np.mgrid[-k : k + 1, -k : k + 1]
    r = np.hypot(yy, xx) * cell / distance
    decay = np.where(r <= 5, np.exp(-r), 0)
    park = fftconvolve(cc * green, decay / decay.sum(), mode="same")
    return np.where((cc >= park) | (area < 2e4), cc, park)


CLASS = {"street_trees": 110, "depave_parking": 120, "green_roof": 130}


def convert(a, city, lulc, tr, kind, rng, crown=20.0, alive=0.573):
    """Land cover after projects: as many 10 m cells as the new cover fills."""
    p = pd.read_pickle(os.path.join(a.work, f"projects_{city}.pkl"))
    p = p[p.type == kind]
    unit = crown * alive if kind == "street_trees" else 1.0
    cells = int(round(p.amount.sum() * unit / 100))
    col = np.floor((p.x.to_numpy() - tr.c) / tr.a).astype(int)
    row = np.floor((p.y.to_numpy() - tr.f) / tr.e).astype(int)
    ok = (row >= 0) & (row < lulc.shape[0]) & (col >= 0) & (col < lulc.shape[1])
    flat = np.unique(row[ok] * lulc.shape[1] + col[ok])
    flat = flat[~np.isin(lulc.ravel()[flat], (0, 10, 80, 95))]
    flat = rng.choice(flat, min(cells, len(flat)), replace=False)
    out = lulc.copy()
    out.ravel()[flat] = CLASS[kind]
    return out, len(flat)


def sensitivity(a):
    """Index per project type and city, and what moves it most (Bandung)."""
    rows, checks = [], {}
    for city in first.CITIES:
        folder = os.path.join(a.first_work, city)
        with rasterio.open(os.path.join(folder, "lulc_current.tif")) as src:
            lulc, tr, crs = src.read(1), src.transform, src.crs
        table = first.biophysical_table(a.first_work, city)
        names, lab = district_labels(a, lulc.shape, tr, crs, city)
        cells = np.bincount(lab.ravel(), minlength=len(names) + 1)[1:]
        base = heat_index(lulc, table)
        if city == "bandung":
            path = first.find(os.path.join(folder, "runs", "current"), "hm")
            with rasterio.open(path) as src:
                ref = src.read(1)
            ok = lab > 0
            checks["largest_difference_from_invest"] = np.abs(base - ref)[ok].max()
            checks["mean_difference_from_invest"] = np.abs(base - ref)[ok].mean()
            print(checks)
        for kind in CLASS:
            new, n = convert(a, city, lulc, tr, kind, np.random.default_rng(SEED))
            gain = heat_index(new, table) - base
            s = np.bincount(lab.ravel(), gain.ravel(), len(names) + 1)[1:]
            for i, d in enumerate(names):
                rows.append((city, kind, d, n, s[i] / cells[i], s[i] * 100))
    d = pd.DataFrame(
        rows,
        columns=[
            "city",
            "project_type",
            "district",
            "city_cells_converted",
            "index_change",
            "index_m2",
        ],
    )
    d.round(6).to_csv(stem(a) + "_districts_index.csv", index=False)
    save_json(stem(a) + "_index_check.json", checks)

    city = "bandung"
    folder = os.path.join(a.first_work, city)
    with rasterio.open(os.path.join(folder, "lulc_current.tif")) as src:
        lulc, tr = src.read(1), src.transform
    table = first.biophysical_table(a.first_work, city)

    def edit(code, column, factor=None, value=None):
        t = table.copy()
        m = t.lucode.isin(code)
        t.loc[m, column] = t.loc[m, column] * factor if factor else value
        return t

    new_classes = list(CLASS.values())
    tries = {
        "shade weight 0.4": (table, (0.4, 0.3, 0.3), 100),
        "shade weight 0.8": (table, (0.8, 0.1, 0.1), 100),
        "cooling distance 450 m": (table, (0.6, 0.2, 0.2), 450),
        "shade of new planting x 0.5": (edit(new_classes, "shade", 0.5), None, 100),
        "shade of new planting x 1.2": (edit(new_classes, "shade", 1.2), None, 100),
        "Kc built-up 0": (edit([50], "kc", value=0.0), None, 100),
        "Kc built-up 0.3": (edit([50], "kc", value=0.3), None, 100),
        "Kc green roof 0.37": (edit([130], "kc", value=0.37), None, 100),
        "Kc green roof 0.64": (edit([130], "kc", value=0.64), None, 100),
        "paving to grass only": (
            edit([120], "shade", value=float(table[table.lucode == 30].shade.iloc[0])),
            None,
            100,
        ),
        "paving to trees only": (
            edit([120], "shade", value=float(table[table.lucode == 10].shade.iloc[0])),
            None,
            100,
        ),
    }
    out = []
    for kind in CLASS:
        rng = np.random.default_rng(SEED)
        new, n = convert(a, city, lulc, tr, kind, rng)
        base = (heat_index(new, table) - heat_index(lulc, table)).sum() / n
        out.append((kind, "middle", base, 0.0))
        for name, (tab, w, dist) in tries.items():
            w = w or (0.6, 0.2, 0.2)
            v = (heat_index(new, tab, w, dist) - heat_index(lulc, tab, w, dist)).sum()
            out.append((kind, name, v / n, v / n / base - 1))
        if kind == "street_trees":
            for name, crown in (("crown 10 m2", 10), ("crown 35 m2", 35)):
                rng = np.random.default_rng(SEED)
                alt, _ = convert(a, city, lulc, tr, kind, rng, crown=crown)
                v = (heat_index(alt, table) - heat_index(lulc, table)).sum() / n
                out.append((kind, name, v, v / base - 1))
    s = pd.DataFrame(
        out, columns=["project_type", "change", "index_per_new_m2", "relative_change"]
    )
    s.round(4).to_csv(stem(a) + "_sensitivity.csv", index=False)
    print(s.round(3).to_string())


def figure(a):
    """Change per district with its low and high value, for the same budget."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = pd.read_csv(stem(a) + "_districts_c.csv")
    d = d[(d.year == 10) & (d.district != "Kota Bandung")]
    order = d[d.project_type == "street_trees"].sort_values("change_c", ascending=False)
    order = list(order.district)
    titles = {
        "street_trees": "Street trees, 10 years after planting",
        "depave_parking": "Paving replaced with planting",
    }
    ink, grey, blue = "#0b0b0b", "#52514e", "#2a78d6"
    fig, ax = plt.subplots(
        1, 2, figsize=(10, 7.5), sharex=True, sharey=True, layout="constrained"
    )
    for k, (kind, title) in zip(ax, titles.items(), strict=True):
        v = d[d.project_type == kind].set_index("district").loc[order]
        n = np.arange(len(v))
        k.hlines(
            n, v.largest_change_c, v.smallest_change_c, color=blue, lw=2, alpha=0.4
        )
        k.plot(v.change_c, n, "o", color=blue, ms=6, mec="white", mew=1)
        k.axvline(0, color=grey, lw=0.8)
        k.set_title(title, loc="left", fontsize=11, color=ink)
        k.set_yticks(n, order, fontsize=8, color=ink)
        k.set_xlabel("Modelled change of mean afternoon air temperature (°C)")
        k.xaxis.label.set(color=grey, size=9)
        k.grid(axis="x", color="#e4e3df", lw=0.8)
        k.set_axisbelow(True)
        k.tick_params(length=0, labelsize=8)
        k.spines[:].set_visible(False)
    fig.suptitle(
        "Rp 50 billion on one project type in Bandung: change per district\n"
        "Dot: middle value. Line: low to high (90%, with crown size for trees).",
        fontsize=11,
        x=0.01,
        ha="left",
        color=ink,
    )
    fig.savefig(stem(a) + "_districts.png", dpi=150)


STAGES = (settings, inputs, invest, test, projects, cooling, sensitivity, figure)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=[f.__name__ for f in STAGES])
    p.add_argument("--city", default="bandung", choices=list(first.CITIES))
    p.add_argument("--first-work", help="work folder of air_cooling_scenarios.py")
    p.add_argument("--features", help="features_v3.npz of air_temperature_model.py")
    p.add_argument("--buildings", help="open_buildings_2023_bandung_4m.tif")
    p.add_argument("--survey-pixels", help="pixel_table_af.csv")
    p.add_argument("--station", help="hourly station file (NOAA ISD, CSV)")
    p.add_argument("--config", help="plan configuration of Task 9")
    p.add_argument("--candidates")
    p.add_argument("--osm", help="candidate extract, with {city} in the path")
    p.add_argument("--distance", type=int, default=100)
    p.add_argument("--radius", type=int, default=500)
    p.add_argument("--work", default=".")
    p.add_argument("--out-analyses", default=".")
    p.add_argument("--out-inference", default=".")
    p.add_argument("--stamp", default="YYMMDD")
    a = p.parse_args()
    globals()[a.stage](a)


if __name__ == "__main__":
    main()
