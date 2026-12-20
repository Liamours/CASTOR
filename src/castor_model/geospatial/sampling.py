"""Compare point sampling with grid centers and area-weighted observations."""

import numpy as np
from pyproj import Transformer
from shapely import Polygon, area, box, intersection

from castor_model.geospatial.landsat import (
    explain_pixel_qa,
    mask_landsat_thermal,
)


def stop_geometry(grid, stops):
    if grid.crs.to_epsg() != 4326 or grid.transform.b or grid.transform.d:
        raise ValueError("Expected an unrotated geographic grid")
    corners = []
    for s in stops:
        x, y = s["lon"], s["lat"]
        r, c = grid.index(x, y)
        if not (0 <= r < grid.height and 0 <= c < grid.width):
            raise ValueError("Stop outside the grid")
        s["cell"] = int(r * grid.width + c)
        corners.append(
            [(x, y), grid.xy(r, c)]
            + [grid.xy(r, c, offset=k) for k in ("ul", "ur", "lr", "ll")]
        )
    return np.array(corners)


def locations(src, xy):
    if not src.crs.is_projected or src.crs.linear_units not in ("metre", "meter"):
        raise ValueError("Source intersections require a metric projection")
    transformer = Transformer.from_crs(4326, src.crs, always_xy=True)
    xx, yy = transformer.transform(xy[..., 0], xy[..., 1])
    col, row = (~src.transform) * (xx, yy)
    result = []
    for x, y in zip(col, row):
        points = [(int(np.floor(j)), int(np.floor(i))) for i, j in zip(x[:2], y[:2])]
        poly = Polygon(np.column_stack((x[2:], y[2:])))
        left, top, right, bottom = poly.bounds
        rr, cc = np.mgrid[
            int(np.floor(top)) : int(np.ceil(bottom)),
            int(np.floor(left)) : int(np.ceil(right)),
        ]
        rr, cc = rr.ravel(), cc.ravel()
        weights = area(intersection(poly, box(cc, rr, cc + 1, rr + 1))) / poly.area
        inside = (
            (rr >= 0) & (rr < src.height) & (cc >= 0) & (cc < src.width) & (weights > 0)
        )
        result.append((points, rr[inside], cc[inside], weights[inside]))
    return result


def scene_samples(thermal, quality, geometry, bits, tolerance):
    dn, qa = thermal.read(1), quality.read(1)
    valid, _ = mask_landsat_thermal(dn, qa, thermal.nodata, bits)
    # Landsat QA value zero has no active flags. Use a positive nodata sentinel if supplied.
    if quality.nodata is not None and quality.nodata > 0:
        valid &= qa != quality.nodata

    def rejected(r, c):
        if quality.nodata and qa[r, c] == quality.nodata:
            return ["missing_quality"]
        return explain_pixel_qa(dn[r, c], qa[r, c], thermal.nodata, bits)[
            "exclusion_reasons"
        ]

    for points, rr, cc, weights in geometry:
        row = []
        for r, c in points:
            if not (0 <= r < thermal.height and 0 <= c < thermal.width):
                row.append((np.nan, 0.0, "outside"))
            elif valid[r, c]:
                row.append((float(dn[r, c]), 1.0, ""))
            else:
                row.append((np.nan, 0.0, "|".join(rejected(r, c))))
        ok = valid[rr, cc]
        frac = weights[ok].sum()
        if frac > 1 + tolerance:
            raise ValueError("Invalid footprint")
        reasons = {why for r, c in zip(rr[~ok], cc[~ok]) for why in rejected(r, c)}
        if weights.sum() < 1 - tolerance:
            reasons.add("outside")
        codes = dn[rr[ok], cc[ok]]
        mean = np.nan
        if frac:
            mean = (
                float(codes[0])
                if np.ptp(codes) == 0
                else np.average(codes, weights=weights[ok])
            )
        row.append((mean, min(frac, 1.0), "|".join(sorted(reasons))))
        yield row


def combine(runs):
    values = [v for v, _, _ in runs if np.isfinite(v)]
    return (
        float(np.mean(values)) if values else np.nan,
        float(np.mean([f for _, f, _ in runs])),
    )
