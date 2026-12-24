"""Task 3: planting positions beside the road, for approval. Nothing is simulated.

The first proposal put trees at a fixed 6 m from the street centreline, which can
fall on the carriageway or on private land. Here each position starts from the
road width and must have open ground beside the kerb:

* road width from the OpenStreetMap ``width`` tag, else lanes x 3 m, else a value
  assumed per road class;
* the trunk stands 1 m behind the edge of the carriageway;
* the first 2 m beside the edge must be free of buildings;
* no trunk within 1 m of another carriageway, so crossings stay open;
* open ground with less than 1 hour of shade, 10:00-15:00 WIB.

Positions stay within 1 m of the road edge because land ownership is not in the
data. Sidewalks, pipes and cables still need a check on site.

    python experiments/planting_proposal.py --settings ... --osm-pbf ... --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from shapely.geometry import box

SPACING_M, KERB_M, CLEAR_M, LANE_M = 10.0, 1.0, 2.0, 3.0
HEIGHT_M, CROWN_M, BASE_M = 10.0, 8.0, 2.5
# Assumed carriageway width (m) when OpenStreetMap has neither width nor lanes.
CLASS_WIDTH = {
    "motorway": 15,
    "trunk": 14,
    "primary": 12,
    "secondary": 9,
    "tertiary": 7,
    "unclassified": 5,
    "residential": 5,
    "living_street": 4,
    "service": 4,
}


def tag(text, key):
    m = re.search(rf'"{key}"=>"([\d.]+)', text if isinstance(text, str) else "")
    return float(m.group(1)) if m else None


def width(row):
    """Carriageway width and where the value comes from."""
    w, n = tag(row.other_tags, "width"), tag(row.other_tags, "lanes")
    if n:
        # Some width tags give one lane, so the lanes set a lower limit.
        return max(w or 0, n * LANE_M), "width and lanes" if w else "lanes"
    if w and w >= 2:
        return w, "width"
    return CLASS_WIDTH[row.highway.replace("_link", "")], "assumed for the road class"


def sample(path, x, y):
    with rasterio.open(path) as src:
        return np.array([v[0] for v in src.sample(np.column_stack([x, y]))], float)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--settings", required=True, help="shade_simulation settings file")
    p.add_argument("--candidates", required=True)
    p.add_argument("--osm-pbf", required=True)
    p.add_argument("--buildings", required=True, help="building.tif, 4 m")
    p.add_argument("--canopy", required=True, help="cdsm.tif, 4 m")
    p.add_argument("--shade", required=True, help="shade hours 10-15 WIB")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.settings, encoding="utf8") as f:
        area = json.load(f)["area"]["bounds_left_bottom_right_top"]
    inner = box(area[0] + 60, area[1] + 60, area[2] - 60, area[3] - 60)
    roads = pyogrio.read_dataframe(
        a.osm_pbf, layer="lines", columns=["osm_id", "name", "highway", "other_tags"]
    ).to_crs("EPSG:32748")
    kind = roads.highway.fillna("").str.replace("_link", "")
    roads = roads[kind.isin(CLASS_WIDTH) & roads.intersects(inner.buffer(50))].copy()
    roads[["width", "source"]] = [width(r) for r in roads.itertuples()]
    roads["width"] = roads["width"].astype(float)
    c = pd.read_csv(a.candidates)
    c = c[(c.project_type == "street_trees") & (c.status == "unverified")]
    use = roads[roads.osm_id.isin(c.osm_id.str[1:])]
    counts, rows = {}, []
    for r in use.itertuples():
        part = r.geometry.intersection(inner)
        for g in getattr(part, "geoms", [part]):
            if g.length < SPACING_M:
                continue
            at = np.arange(SPACING_M / 2, g.length, SPACING_M)
            q = shapely.line_interpolate_point(g, at)
            ahead = shapely.line_interpolate_point(g, np.minimum(at + 0.5, g.length))
            back = shapely.line_interpolate_point(g, np.maximum(at - 0.5, 0))
            dx = shapely.get_x(ahead) - shapely.get_x(back)
            dy = shapely.get_y(ahead) - shapely.get_y(back)
            n = np.hypot(dx, dy)
            for side in (-1, 1):
                nx, ny = -dy / n * side, dx / n * side
                x0 = shapely.get_x(q) + nx * r.width / 2
                y0 = shapely.get_y(q) + ny * r.width / 2
                rows.append(
                    pd.DataFrame(
                        {
                            "osm_way_id": r.osm_id,
                            "street": r.name,
                            "highway": r.highway,
                            "road_width_m": r.width,
                            "width_source": r.source,
                            "x": x0 + nx * KERB_M,
                            "y": y0 + ny * KERB_M,
                            "x_far": x0 + nx * CLEAR_M,
                            "y_far": y0 + ny * CLEAR_M,
                        }
                    )
                )
    d = pd.concat(rows, ignore_index=True)
    counts["positions beside candidate streets"] = len(d)

    def keep(mask, why):
        nonlocal d
        counts[why] = int((~mask).sum())
        d = d[mask].reset_index(drop=True)

    built = (sample(a.buildings, d.x, d.y) == 1) | (
        sample(a.buildings, d.x_far, d.y_far) == 1
    )
    keep(~built, "dropped: building within 2 m of the road edge")
    keep(sample(a.canopy, d.x, d.y) == 0, "dropped: already under a tree")
    shade = sample(a.shade, d.x, d.y)
    keep(shade < 1, "dropped: 1 hour of shade or more, or no value")
    lanes = shapely.STRtree(
        roads.geometry.buffer(roads.width / 2 + KERB_M - 0.01, cap_style="flat").values
    )
    hit = lanes.query(shapely.points(d.x, d.y), predicate="intersects")[0]
    keep(~np.isin(np.arange(len(d)), hit), "dropped: on or within 1 m of a carriageway")
    free = np.ones(len(d), bool)
    pts = np.column_stack([d.x, d.y])
    from scipy.spatial import cKDTree

    for i, j in sorted(cKDTree(pts).query_pairs(SPACING_M / 2)):
        if free[i] and free[j]:
            free[j] = False
    keep(free, "dropped: within 5 m of another new tree")
    counts["proposed trees"] = len(d)
    g = gpd.GeoDataFrame(
        d.drop(columns=["x", "y", "x_far", "y_far"]),
        geometry=gpd.points_from_xy(d.x, d.y),
        crs="EPSG:32748",
    )
    g["height_m"], g["crown_width_m"], g["crown_base_m"] = HEIGHT_M, CROWN_M, BASE_M
    os.makedirs(a.out, exist_ok=True)
    g.to_crs("EPSG:4326").to_file(
        os.path.join(a.out, "planting_proposal_v2_trees.geojson"), driver="GeoJSON"
    )
    summary = {
        "status": "waiting for approval, not simulated",
        "counts": counts,
        "streets": int(d.osm_way_id.nunique()),
        "trees_by_width_source": d.width_source.value_counts().to_dict(),
        "tree": {"height_m": HEIGHT_M, "crown_m": CROWN_M, "crown_base_m": BASE_M},
        "top_streets": d.street.fillna("(no name)").value_counts().head(10).to_dict(),
        "not_checked": ["land ownership", "sidewalk width", "pipes and cables"],
    }
    path = os.path.join(a.out, "planting_proposal_v2_summary.json")
    with open(path, "w", encoding="utf8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
