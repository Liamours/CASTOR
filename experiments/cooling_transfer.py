"""The Bandung °C model in other cities, and tests of that transfer.

The model of ``air_cooling_model.py`` (without position) is fitted once, on 100 resampled sets of
Bandung blocks, and then only applied. No other city has a survey, so its °C values are a transfer.

    python experiments/cooling_transfer.py layers --city CITY --work DIR ...   map inputs, 30 m
    python experiments/cooling_transfer.py models --work DIR ...               the 100 frozen fits
    python experiments/cooling_transfer.py parts  --work DIR ...               parts of Bandung left out
    python experiments/cooling_transfer.py points --work DIR ...               measurements in other cities
    python experiments/cooling_transfer.py stations --work DIR ...            weather stations in three cities
    python experiments/cooling_transfer.py city   --city CITY --work DIR ...   °C change of a plan
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from pyproj import Transformer

sys.path.insert(0, os.path.dirname(__file__))

import air_cooling_model as m  # noqa: E402
from air_temperature_model import BLOCK_M, N_BOOT, extract_canopy, fit_predict, smooth  # noqa: E402
from castor_model.evaluation.splits import assign_spatial_block_ids  # noqa: E402

COLS = list(m.columns())
UTM = m.first.UTM
CHANGED = ("canopy", "wc_30", "wc_50", "bld_presence")  # range check of the protocol
KINDS = ("street_trees", "depave_parking")


def save(path, X, z):
    np.savez_compressed(path, X=X, names=np.array(COLS), **{k: z[k] for k in ("mask", "transform", "crs")})


def layers(a):
    """The 32 inputs of the model on the 30 m grid of a city."""
    out = os.path.join(a.work, "layers", a.city + ".npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if a.city == "bandung":
        z = m.load(a)
        return save(out, z["X"], z)
    z = np.load(a.city_layers)
    names = list(map(str, z["names"]))
    tr = Affine(*z["transform"])
    canopy = extract_canopy(a.canopy, z["mask"].shape, tr, rasterio.crs.CRS.from_wkt(str(z["crs"])))["canopy_share_2m"]
    base = {n: canopy if n == "canopy" else z["X"][names.index(n)] for n in (*m.COOLER, *m.WARMER, *m.FIXED)}
    for n, v in base.items():
        print(n, "missing inside the city:", int(np.isnan(v[z["mask"]]).sum()))
    save(out, np.stack([smooth(base[c.rsplit("_", 1)[0]], k) for c, k in m.columns().items()]), z)


def load(a, city):
    z = np.load(os.path.join(a.work, "layers", city + ".npz"))
    return {k: z[k] for k in z.files}


def survey(a):
    z = load(a, "bandung")
    t = pd.read_csv(a.survey_pixels)
    X = pd.DataFrame(z["X"][:, t.row, t.col].T, columns=COLS).astype(float).round(m.DIGITS)
    ok = X.notna().all(axis=1).to_numpy()
    t = t[ok].reset_index(drop=True)
    return X[ok].reset_index(drop=True), t, np.asarray(assign_spatial_block_ids(t.x, t.y, block_size_m=BLOCK_M))


def models(a):
    """The same 100 fits as ``air_cooling_model.cooling``."""
    X, t, blocks = survey(a)
    y, ids = t.air_temp_c.to_numpy(), np.unique(blocks)
    where = {b: np.flatnonzero(blocks == b) for b in ids}

    def fit(n):
        rng = np.random.default_rng(m.SEED + n)
        i = np.concatenate([where[b] for b in rng.choice(ids, len(ids))])
        return m.Cooling(seed=m.SEED + n, position=False).fit(X.iloc[i], None, y[i])

    with ThreadPoolExecutor(m.JOBS) as pool:
        fits = list(pool.map(fit, range(1, m.REFITS + 1)))
    whole = m.Cooling(position=False).fit(X, None, y)
    with open(os.path.join(a.work, "frozen_models.pkl"), "wb") as f:
        pickle.dump({"fits": fits, "whole": whole, "low": X.min(), "high": X.max(), "mean_c": y.mean()}, f)
    print(len(fits), "fits on", len(X), "pixels")


def frozen(a):
    with open(os.path.join(a.work, "frozen_models.pkl"), "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- tests


def spread_error(y, p, part):
    """Error of the differences between places: the mean error of each part is removed."""
    e = pd.Series(p - y)
    return float(np.sqrt(((e - e.groupby(part).transform("mean")) ** 2).mean()))


def parts(a):
    X, t, blocks = survey(a)
    y, xy = t.air_temp_c.to_numpy(), t[["x", "y"]].to_numpy() / 1000
    z = np.load(a.features)
    F = pd.DataFrame(z["X"][:, t.row, t.col].T, columns=list(map(str, z["names"])))
    assert F.shape[1] == 189 and F.notna().all().all()
    east = t.x > t.x.median()
    north = t.y > t.groupby(east).y.transform("median")
    part = (2 * east + north).to_numpy(int)
    runs = [f"d{d}_r{r}" for d in m.DISTANCES for r in m.RADII]
    V = pd.DataFrame({r: np.load(os.path.join(a.invest, f"invest_{r}.npy")) for r in runs})
    V = V.iloc[: len(t)].assign(elevation=X.elevation_m_30m)
    pred = {k: np.zeros(len(y)) for k in ("mean of training", "invest", "invest_elevation", "shandas_rf_189_inputs", "ours_no_position")}

    def line(cols, tr, te):
        A = np.column_stack([np.ones(len(y)), V[cols]])
        w = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
        return A[te] @ w, np.mean((A[tr] @ w - y[tr]) ** 2), w

    for k in range(4):
        tr, te = np.flatnonzero(part != k), np.flatnonzero(part == k)
        pred["mean of training"][te] = y[tr].mean()
        fits = {r: line([r], tr, te) for r in runs}
        good = {r: v for r, v in fits.items() if v[2][1] > 0} or fits
        best = min(good, key=lambda r: good[r][1])
        pred["invest"][te] = good[best][0]
        pred["invest_elevation"][te] = line([best, "elevation"], tr, te)[0]
        pred["ours_no_position"][te] = m.Cooling(position=False).fit(X.iloc[tr], None, y[tr]).cover(X.iloc[te])
        pred["shandas_rf_189_inputs"][te] = fit_predict("shandas_rf", F.iloc[tr], xy[tr], y[tr], blocks[tr], F.iloc[te], xy[te])[0]
        print("part", k, len(te), "pixels", flush=True)
    rng = np.random.default_rng(m.SEED)
    groups = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(N_BOOT)]
    boot = {k: np.array([spread_error(y[i], p[i], part[i]) for i in draws]) for k, p in pred.items()}
    rows = []
    for k, p in pred.items():
        cut = 1 - boot["ours_no_position"] / boot[k]
        rows.append({"model": k, "pixels": len(y), "rmse": np.sqrt(np.mean((p - y) ** 2)), "rmse_of_differences": spread_error(y, p, part), "spearman_mean_of_parts": np.mean([pd.Series(p[part == j]).corr(pd.Series(y[part == j]), method="spearman") for j in range(4)]), "ours_lower_by": 1 - spread_error(y, pred["ours_no_position"], part) / spread_error(y, p, part), "low_95": np.quantile(cut, 0.025), "high_95": np.quantile(cut, 0.975)})
        rows[-1] |= {f"rmse_part_{j}": np.sqrt(np.mean((p - y)[part == j] ** 2)) for j in range(4)}
    d = pd.DataFrame(rows)
    d.round(4).to_csv(os.path.join(a.out, f"parts_of_bandung-{a.stamp}.csv"), index=False)
    t[["row", "col", "x", "y", "air_temp_c"]].assign(part=part, **pred).to_csv(os.path.join(a.out, f"parts_of_bandung-{a.stamp}_predictions.csv"), index=False)
    print(d.round(3).T.to_string())


def at_points(a, city, lon, lat):
    """Model prediction, InVEST heat (1 - index), built-up share and range check at points."""
    z, f = load(a, city), frozen(a)
    x, y = Transformer.from_crs("EPSG:4326", str(z["crs"]), always_xy=True).transform(np.asarray(lon), np.asarray(lat))
    c, r = ~Affine(*z["transform"]) * (x, y)
    r, c = np.floor(r).astype(int), np.floor(c).astype(int)
    h, w = z["mask"].shape
    ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    X = pd.DataFrame(np.nan, index=range(len(ok)), columns=COLS)
    X.loc[ok] = z["X"][:, r[ok], c[ok]].T.astype(float).round(m.DIGITS)
    ok &= X.notna().all(axis=1).to_numpy()
    out = pd.DataFrame({"ours": np.nan, "ours_limited_to_bandung_range": np.nan}, index=X.index)
    if ok.any():
        out.loc[ok, "ours"] = f["whole"].cover(X[ok])
        out.loc[ok, "ours_limited_to_bandung_range"] = f["whole"].cover(X[ok].clip(f["low"], f["high"], axis=1))
    with rasterio.open(os.path.join(a.work, "hm", city + ".tif")) as s:
        x, y = Transformer.from_crs("EPSG:4326", s.crs, always_xy=True).transform(np.asarray(lon), np.asarray(lat))
        v = np.array([q[0] for q in s.sample(zip(x, y))], float)
        out["invest_heat"] = 1 - np.where((v < 0) | (v > 1), np.nan, v)
    out["built_450m"], out["elevation_m"] = X.wc_50_450m, X.elevation_m_30m
    return out


def points(a):
    """Order and size of measured differences in Makassar and Jakarta."""
    mk = pd.read_csv(os.path.join(a.measurements, "makassar_2014_day.csv")).dropna(subset="air_temp_c")
    jk = pd.read_csv(os.path.join(a.measurements, "jakarta_2011_2012_day.csv")).dropna(subset="lat")
    tests = {"makassar 2014": ("makassar", mk), "jakarta north-south": ("jakarta", jk[jk.route == "north-south"]), "jakarta east-west": ("jakarta", jk[jk.route == "east-west"])}
    rng, rows, keep = np.random.default_rng(m.SEED), [], []
    for name, (city, d) in tests.items():
        p = at_points(a, city, d.lon, d.lat)
        y = d.air_temp_c.to_numpy()
        keep.append(d.reset_index(drop=True).assign(test=name).join(p))
        for k in ("ours", "ours_limited_to_bandung_range", "invest_heat", "built_450m"):
            ok = p[k].notna().to_numpy()
            u, v = y[ok], p[k][ok].to_numpy()
            rho = lambda i: pd.Series(u[i]).corr(pd.Series(v[i]), method="spearman")
            b = np.array([rho(rng.integers(0, len(u), len(u))) for _ in range(2000)])
            r = {"test": name, "predictor": k, "points": len(u), "spearman": rho(np.arange(len(u))), "low_95": np.nanquantile(b, 0.025), "high_95": np.nanquantile(b, 0.975), "measured_range_c": np.ptp(u), "measured_sd_c": u.std()}
            if k.startswith("ours"):  # the other two are no temperatures
                r |= {"predicted_range_c": np.ptp(v), "error_of_differences_c": np.std(v - u), "mean_error_c": np.mean(v - u)}
            rows.append(r)
    d = pd.DataFrame(rows)
    d.round(4).to_csv(os.path.join(a.out, f"other_cities_points-{a.stamp}.csv"), index=False)
    pd.concat(keep).round(4).to_csv(os.path.join(a.out, f"other_cities_points-{a.stamp}_values.csv"), index=False)
    print(d.round(2).to_string())


def stations(a):
    """Dry-season afternoon differences between weather stations, measured and predicted."""
    import glob

    rows = []
    for name in ("jakarta", "medan", "makassar"):
        parts = []
        for f in sorted(glob.glob(os.path.join(a.stations, name, "*.psv"))):
            d = pd.read_csv(f, sep="|", usecols=["STATION", "Station_name", "DATE", "LATITUDE", "LONGITUDE", "temperature"], low_memory=False)
            parts.append(d.rename(columns={"STATION": "id", "Station_name": "station", "LATITUDE": "lat", "LONGITUDE": "lon", "temperature": "t", "DATE": "time"}))
        if name == "makassar":  # the harbor station is only in the older hourly archive
            for f in sorted(glob.glob(os.path.join(a.stations, "makassar_isd", "isd_97182099999_*.csv"))):
                d = pd.read_csv(f, usecols=["STATION", "NAME", "DATE", "LATITUDE", "LONGITUDE", "TMP"], low_memory=False)
                v = d.TMP.str.split(",").str[0].astype(float) / 10
                parts.append(pd.DataFrame({"id": d.STATION.astype(str), "station": d.NAME, "time": d.DATE, "lat": d.LATITUDE, "lon": d.LONGITUDE, "t": v.where(v < 100)}))
        d = pd.concat(parts, ignore_index=True)
        d["time"] = pd.to_datetime(d.time, errors="coerce")
        zone = 8 if name == "makassar" else 7
        local = d.time + pd.Timedelta(hours=zone)
        d = d[local.dt.month.between(6, 9) & local.dt.hour.between(13, 16) & d.t.between(15, 45)].assign(hour=local.dt.floor("h"))
        w = d.pivot_table(index="hour", columns="id", values="t")
        at = d.groupby("id").agg(station=("station", "first"), lat=("lat", "median"), lon=("lon", "median"))
        p = at_points(a, name, at.lon, at.lat).set_index(at.index)
        ids = list(w.columns)
        for i, one in enumerate(ids):
            for two in ids[i + 1 :]:
                both = w[[one, two]].dropna()
                if len(both):
                    diff = both[one] - both[two]
                    rows.append({"city": name, "station_1": at.station[one], "station_2": at.station[two], "hours": len(both), "measured_difference_c": diff.mean(), "predicted_difference_c": p.ours[one] - p.ours[two], "predicted_limited_range_c": p.ours_limited_to_bandung_range[one] - p.ours_limited_to_bandung_range[two], "invest_heat_difference": p.invest_heat[one] - p.invest_heat[two]})
    d = pd.DataFrame(rows)
    d.round(3).to_csv(os.path.join(a.out, f"other_cities_stations-{a.stamp}.csv"), index=False)
    print(d.round(2).to_string())


# ---------------------------------------------------------------- a plan in one city


def added(z, pts, kind, area, site_crs):
    """Model columns after projects; like ``air_cooling_model.changed`` for any city."""
    tr = Affine(*z["transform"])
    p = pts[pts.type == kind]
    x, y = Transformer.from_crs(site_crs, str(z["crs"]), always_xy=True).transform(p.x.to_numpy(), p.y.to_numpy())
    col, row = np.floor((x - tr.c) / tr.a).astype(int), np.floor((y - tr.f) / tr.e).astype(int)
    base = {n: z["X"][COLS.index(f"{n}_30m")] for n in ("canopy", "wc_30", "wc_50")}
    new = np.zeros(base["canopy"].shape)
    ok = (row >= 0) & (row < new.shape[0]) & (col >= 0) & (col < new.shape[1])
    np.add.at(new, (row[ok], col[ok]), p.amount.to_numpy()[ok] * area / 900)
    if kind == "street_trees":
        layer = {"canopy": np.minimum(base["canopy"] + new, 1)}
    else:
        new = np.minimum(new, base["wc_50"])
        layer = {"wc_30": base["wc_30"] + new, "wc_50": base["wc_50"] - new}
    return {f"{n}_{s}": np.round(smooth(v, k).astype(float), m.DIGITS) for n, v in layer.items() for s, k in m.SCALES.items()}, new > 0


def city(a):
    """°C change of what the budget buys of each type (as in Bandung) and of the plan itself."""
    z, f = load(a, a.city), frozen(a)
    with open(a.config, encoding="utf8") as g:
        name = json.load(g)["city"]
    assert name == a.city, (name, a.city)
    # Writes projects_{city}.pkl and .csv to the output folder: the budget spent on one type.
    m.projects(argparse.Namespace(**{**vars(a), "work": a.out}))
    pts = pd.read_pickle(os.path.join(a.out, f"projects_{a.city}.pkl"))
    info = pd.read_csv(os.path.join(a.out, f"projects_{a.city}.csv")).set_index("project_type")
    names, lab = m.district_labels(a, z["mask"].shape, Affine(*z["transform"]), str(z["crs"]), a.city)
    now = pd.DataFrame(z["X"].reshape(len(COLS), -1).T, columns=COLS)
    ok = ((lab > 0) & z["mask"]).ravel() & now.notna().all(axis=1).to_numpy()
    missing = 1 - ok.sum() / ((lab > 0) & z["mask"]).sum()
    keep = np.flatnonzero(ok)
    now, zone = now.iloc[keep].astype(float).round(m.DIGITS).reset_index(drop=True), lab.ravel()[keep]
    size = np.bincount(zone, minlength=len(names) + 1)[1:]
    cases = [("street_trees", y, s) for y in m.CROWN for s in range(3)] + [("depave_parking", 10, 0)]
    after, treated = {}, None
    for kind, year, s in cases:
        if not (pts.type == kind).any():
            continue
        area = m.CROWN[year][s] * m.ALIVE[year] if kind == "street_trees" else 1.0
        new, where = added(z, pts, kind, area, f"EPSG:{UTM[a.city]}")
        after[kind, year, s] = {c: v.ravel()[keep] for c, v in new.items()}
        if (kind, year, s) == ("street_trees", 10, 1):
            treated = where.ravel()[keep]
    main = ("street_trees", 10, 1)
    # Only cells near a project change, so only those are predicted.
    near = {k: np.flatnonzero(np.any([v != now[c].to_numpy() for c, v in new.items()], axis=0)) for k, new in after.items()}
    before = {k: now.iloc[i] for k, i in near.items()}
    then = {k: before[k].assign(**{c: v[near[k]] for c, v in after[k].items()}) for k in after}
    lim = lambda d: d.clip(f["low"], f["high"], axis=1)
    inside = lim(before[main]), lim(then[main])
    after.clear()

    def one(fit):
        fit.tree.set_params(n_jobs=1)
        out = {}
        for k, i in near.items():
            change = fit.cover(then[k]) - fit.cover(before[k])
            assert change.max() < 1e-9, "a project cannot warm a cell"
            out[k] = np.bincount(zone[i], change, len(names) + 1)[1:] / size
            if k == main:
                cells = np.zeros(len(zone))
                cells[i] = change
        return out, cells, (fit.cover(inside[1]) - fit.cover(inside[0])).sum() / len(zone)

    with ThreadPoolExecutor(a.jobs) as pool:
        done = list(pool.map(one, f["fits"]))
    cells = np.mean([c for _, c, _ in done], axis=0)
    grid = np.full(z["mask"].size, np.nan, np.float32)
    grid[keep] = cells
    m.write(argparse.Namespace(out_inference=a.out), f"air_temp_change_street_trees_year10_c-{a.stamp}.tif", grid, z)
    rows = []
    for kind, year in dict.fromkeys((k, y) for k, y, _ in near):
        e = [np.array([d[kind, year, s] for d, _, _ in done]) for s in range(3 if kind == "street_trees" else 1)]
        lo, mid, hi = e[0], e[len(e) // 2], e[-1]
        amount = info.quantity[kind]
        whole = [(v * size).sum(1) / size.sum() for v in (lo, mid, hi)]
        table = [("whole city", *whole, size.sum())] + [(d, lo[:, i], mid[:, i], hi[:, i], size[i]) for i, d in enumerate(names)]
        for d, s, c, g, n in table:
            if n:
                rows.append({"project_type": kind, "year": year, "district": d, "city_quantity": amount, "change_c": c.mean(), "smallest_change_c": np.quantile(s, 0.95), "largest_change_c": np.quantile(g, 0.05), "degree_hectares_per_1000_units": c.mean() * n * 0.09 / (amount / 1000) if d == "whole city" else np.nan})
    d = pd.DataFrame(rows)
    d.round(6).to_csv(os.path.join(a.out, f"temperature-{a.stamp}_districts.csv"), index=False)
    # Range check of the protocol
    out = (now < f["low"]) | (now > f["high"])
    risky = [c for c in COLS if c.rsplit("_", 1)[0] in CHANGED]
    pd.DataFrame({"input": COLS, "share_of_city_outside": out.mean().to_numpy(), "share_of_cells_with_new_trees_outside": out[treated].mean().to_numpy(), "bandung_low": f["low"].to_numpy(), "bandung_high": f["high"].to_numpy(), "city_median": now.median().to_numpy()}).round(4).to_csv(os.path.join(a.out, f"temperature-{a.stamp}_range.csv"), index=False)
    limited = float(np.mean([v for _, _, v in done]))
    mean = float(cells.mean())
    with rasterio.open(a.population) as s:
        v = s.read(1).astype(float)
        r, c = np.nonzero(v > 0)
        lon, lat = s.xy(r, c)
    x, y = Transformer.from_crs("EPSG:4326", str(z["crs"]), always_xy=True).transform(np.asarray(lon), np.asarray(lat))
    c2, r2 = ~Affine(*z["transform"]) * (x, y)
    r2, c2 = np.floor(r2).astype(int), np.floor(c2).astype(int)
    q = (r2 >= 0) & (r2 < z["mask"].shape[0]) & (c2 >= 0) & (c2 < z["mask"].shape[1])
    h = np.full(len(q), np.nan)
    h[q] = grid.reshape(z["mask"].shape)[r2[q], c2[q]]
    n, k = v[r, c], np.isfinite(h)
    stay, outside = abs(limited / mean - 1), float(out[risky][treated].any(axis=1).mean())
    s = {"city": a.city, "city_mean_c": mean, "homes_mean_c": float((h[k] * n[k]).sum() / n[k].sum()), "residents_with_0_01_c": float(n[k][h[k] <= -0.01].sum() / n[k].sum()), "largest_cell_c": float(cells.min()), "city_mean_limited_to_bandung_range_c": limited, "change_when_limited": stay, "cells_with_trees_outside_range": outside, "city_cells_outside_elevation": float(out.elevation_m_30m.mean()), "city_pixels_without_inputs": float(missing), "may_be_used": bool(stay <= 0.25 and outside <= 0.2)}
    with open(os.path.join(a.out, f"temperature-{a.stamp}.json"), "w", encoding="utf8") as g:
        json.dump(s, g, indent=1)
    print(json.dumps(s, indent=1))
    print(d[d.district == "whole city"].round(5).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["layers", "models", "parts", "points", "stations", "city"])
    p.add_argument("--city", default="bandung", choices=list(UTM))
    p.add_argument("--work", required=True, help="folder with layers/, hm/ and frozen_models.pkl")
    for n in ("city-layers", "canopy", "features", "buildings", "survey-pixels", "invest", "measurements", "stations", "first-work", "config", "candidates", "osm", "population"):
        p.add_argument("--" + n)
    p.add_argument("--out", default=".")
    p.add_argument("--stamp", default="YYMMDD")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    globals()[a.stage](a)


if __name__ == "__main__":
    main()
