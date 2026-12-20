"""Local east/north metres. Shadows use projected, opaque horizontal outlines."""

import numpy as np
import pandas as pd
from pvlib.solarposition import get_solarposition
from shapely import Polygon, union_all
from shapely.affinity import translate


def sun(times, lat, lon):
    stamps = pd.DatetimeIndex(times)
    if stamps.tz is None or not stamps.is_unique:
        raise ValueError("Use unique timezone-aware observations")
    solar = get_solarposition(stamps, lat, lon)
    if (solar.elevation <= 0).any():
        raise ValueError("Daylight required")
    bearing = np.deg2rad(solar.azimuth)
    slope = -1 / np.tan(np.deg2rad(solar.elevation))
    return list(zip(slope * np.sin(bearing), slope * np.cos(bearing)))


def project(shape, height, vector, solid=False):
    if height < 0 or not shape.is_valid:
        raise ValueError("Invalid obstruction")
    dx, dy = np.multiply(height, vector)
    shadow = translate(shape, dx, dy)
    if not solid:
        return shadow
    # Extrude each exterior edge to ground for a vertical building.
    if shape.interiors:
        raise ValueError("Divide buildings with courtyards into simple footprints")
    edges = list(shape.exterior.coords)
    sides = [
        Polygon([(x, y), (u, v), (u + dx, v + dy), (x + dx, y + dy)])
        for (x, y), (u, v) in zip(edges, edges[1:])
    ]
    return union_all([shape, shadow] + [s for s in sides if s.area > 0])


def mask(wait, objects, vector):
    return wait.intersection(
        union_all(
            [
                project(o["shape"], o["height"], vector, o.get("solid", False))
                for o in objects
            ]
        )
    )


def validation(pred, obs, weights, area):
    if not (
        len(pred) == len(obs) == len(weights) > 0 and min(weights) > 0 and area > 0
    ):
        raise ValueError("Missing comparable observations")
    inter = np.array([p.intersection(o).area for p, o in zip(pred, obs)])
    union = np.array([p.union(o).area for p, o in zip(pred, obs)])
    error = np.array([abs(p.area - o.area) * 100 / area for p, o in zip(pred, obs)])
    return dict(
        mae=float(np.average(error, weights=weights)),
        iou=float(inter @ weights / (union @ weights)) if union.sum() else None,
        observed=any(o.area > 0 for o in obs),
        empty=int((union == 0).sum()),
        n=len(obs),
    )


def qualify(gains, weights, error):
    means = {
        key: [float(np.average(v, weights=weights)) for v in family]
        for key, family in gains.items()
    }
    eligible = [k for k, values in means.items() if values and min(values) > error]
    prefer = [
        k
        for k in eligible
        if all(min(means[k]) - max(means[j]) > error for j in eligible if j != k)
    ]
    return dict(means=means, qualified=eligible, retain=prefer or eligible)


def compare(sites):
    use = [s for s in sites if s["projection"]["observed"]]
    if not use:
        return dict(n=0, passes=False, retain={})
    scores = {
        m: {k: float(np.mean([s[m][k] for s in use])) for k in ("mae", "iou")}
        for m in ("projection", "roof")
    }
    p, r = scores["projection"], scores["roof"]
    passes = p["mae"] < r["mae"] and p["iou"] > r["iou"]
    keep = {
        s["id"]: s["screen"]
        for s in use
        if passes and s["projection"]["iou"] > s["roof"]["iou"]
    }
    return dict(n=len(use), passes=passes, retain=keep, **scores)


def evaluate(site):
    wait = site["waiting"]
    if wait.area <= 0 or not wait.is_valid:
        raise ValueError("Invalid footprint")
    times, duration = site["times"], site["hours"]
    obs = [p.intersection(wait) for p in site["traced"]]
    vectors = sun(times, site["lat"], site["lon"])
    if len(times) != len(duration) or len(obs) != len(times):
        raise ValueError("Unpaired timestamps")
    current = [mask(wait, site["objects"], v) for v in vectors]
    roof = wait.intersection(
        union_all([o["shape"] for o in site["objects"] if o["kind"] == "roof"])
    )
    summary = dict(
        id=site["id"],
        projection=validation(current, obs, duration, wait.area),
        roof=validation([roof] * len(obs), obs, duration, wait.area),
    )
    rows, gains = [], {}
    for name, options in {
        "existing": [None],
        "static_roof": [None],
        **site["options"],
    }.items():
        for j, option in enumerate(options):
            changes = []
            for i, (v, t, h) in enumerate(zip(vectors, times, duration)):
                shade = roof if name == "static_roof" else current[i]
                if option:
                    shade = shade.union(mask(wait, [option], v))
                extra = shade.area - current[i].area
                changes.append(100 * extra / wait.area)
                transmission = option["transmission"] if option else 0
                if not 0 <= transmission <= 1:
                    raise ValueError("Invalid transmission")
                rows.append(
                    dict(
                        id=site["id"],
                        timestamp=t,
                        hours=h,
                        source=site["source"],
                        role=site["role"],
                        option=name,
                        scenario=j,
                        height=option["height"] if option else None,
                        outline=option["shape"].wkt if option else None,
                        transmission=transmission,
                        shaded=shade.area,
                        usable=wait.area,
                        observed_fraction=obs[i].area / wait.area,
                        error_pp=100 * abs(shade.area - obs[i].area) / wait.area,
                        gain_pp=changes[-1],
                        additional_m2=extra,
                        additional_m2h=extra * h,
                        attenuated_m2h=extra * h * (1 - transmission),
                        intersection_m2=shade.intersection(obs[i]).area,
                        union_m2=shade.union(obs[i]).area,
                    )
                )
            if option:
                gains.setdefault(name, []).append(changes)
    summary["screen"] = {
        stage: qualify(
            {k: gains[k] for k in group}, duration, summary["projection"]["mae"]
        )
        for stage, group in site["stages"].items()
    }
    return rows, summary
