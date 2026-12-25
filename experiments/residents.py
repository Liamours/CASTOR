"""Add the residents near each candidate site, so that a plan can put cooling where people live.

    python experiments/residents.py --candidates CSV --population TIF --out CSV.GZ

``residents_near`` is the number of residents around a site, weighted by distance with a
Gaussian of 60 m and spread over the size of the site. The scale of 60 m follows the 60 to 90 m of
Ziter et al. (2019). With this column, ``castor_plan.py`` counts cooling times residents.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.spatial import cKDTree

HOME_M = 60.0


def near(x, y, size, px, py, people):
    """Residents weighted by exp(-d2 / 2s2), where s combines 60 m and the site size."""
    wide = np.sqrt(HOME_M**2 + np.asarray(size, float) ** 2 / 12)
    cells = cKDTree(np.column_stack([px, py])).query_ball_point(np.column_stack([x, y]), 3 * wide)
    out = np.zeros(len(wide))
    for i, c in enumerate(cells):
        d2 = (px[c] - x[i]) ** 2 + (py[c] - y[i]) ** 2
        # The factor keeps the sum of the weights equal for small and large sites.
        out[i] = (people[c] * np.exp(-d2 / (2 * wide[i] ** 2))).sum() * (HOME_M / wide[i]) ** 2
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for n in ("candidates", "population", "out"):
        p.add_argument("--" + n, required=True)
    p.add_argument("--crs", default="EPSG:32748")
    a = p.parse_args()
    d = pd.read_csv(a.candidates)
    to = Transformer.from_crs("EPSG:4326", a.crs, always_xy=True)
    with rasterio.open(a.population) as src:
        v = src.read(1).astype(float)
        r, c = np.nonzero(v > 0)
        lon, lat = src.xy(r, c)
    px, py = to.transform(np.asarray(lon), np.asarray(lat))
    x, y = to.transform(d.lon.to_numpy(), d.lat.to_numpy())
    size = np.maximum(d.length_m.fillna(0), np.sqrt(d.area_m2.fillna(0)))
    d["residents_near"] = near(x, y, size, px, py, v[r, c]).round(2)
    d.to_csv(a.out, index=False)
    print(len(d), "sites", d.residents_near.describe().round(1).to_dict())


if __name__ == "__main__":
    main()
