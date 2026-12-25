"""Plan of one city at Rp 50 billion against hottest areas first and a plan without residents.

    python plan_compare.py REPO_EXPERIMENTS CANDIDATES OUT [UNIT_COSTS_JSON]

CASTOR_CONFIG names another plan configuration than that of Bandung.
"""
import json, os, sys

import numpy as np
import pandas as pd

exp, candidates, out, *prices = sys.argv[1:]
sys.path.insert(0, exp)
from castor_plan import allocate, case, check, load_sites, options, prepare, totals, unit_value

config = json.load(open(os.environ.get("CASTOR_CONFIG") or os.path.join(exp, "configs/bandung_plan.json")))
for t, v in (json.load(open(prices[0])) if prices else {}).items():
    config["unit_cost_rp"][t]["middle"] = v
sites, config, notes, _ = prepare(load_sites(candidates, config), config)
o = options(sites, case(config))
value, names, B = unit_value(o, 0.5), sites.district.dropna().unique(), 50e9
q, _ = allocate(o, value, B)
check(o, q, B)
everything, _ = allocate(o, value, 1e15)
# The same goal, but every site counts one resident.
blind, _ = allocate(o, unit_value(o.assign(residents=1.0), 0.5), B)


def hottest():
    """Sites with a known surface temperature, hottest first (rule of Task 11)."""
    best = (o.cooling * o.cap / o.cost).to_numpy()
    r, left, taken = np.zeros(len(o), int), B, set()
    v = o[["site", "cap", "fixed", "unit"]].to_numpy()
    for i in np.lexsort((-best, -o.surface.to_numpy())):
        site, cap, fixed, unit = v[i]
        if site in taken or np.isnan(o.surface.iat[i]):
            continue
        n = min(cap, (left - fixed) // unit)
        if n < 1:
            break
        r[i], left = n, left - fixed - n * unit
        taken.add(site)
    check(o, r, B)
    return r


ok = sites.status == "unverified"
known = float(sites.surface_temp_median_c[ok].notna().mean())
rows = []
for name, x in (("benefit per rupiah (CASTOR)", q), ("hottest areas first", hottest() if known > 0.95 else None), ("plan without residents", blind), ("all possible projects", everything)):
    if x is None:
        rows.append({"plan": name + ": not possible, surface temperature missing"})
        continue
    t = totals(o, x, names)
    trees = (o.type == "street_trees").to_numpy()
    rows.append({"plan": name, "spent_rp": t["spent_rp"], "sites": t["sites"], "trees": int(x[trees].sum()), "other_m2": int(x[~trees].sum()), "districts_served": t["districts_served"], "districts": len(names), "cooling_index_m2": t["cooling_index_m2"], "carbon_t": t["carbon_t"], "resident_cooling": t["resident_cooling"], "score": x @ value})
d = pd.DataFrame(rows)
d["share_of_sites_with_surface_temperature"] = known
d.round(4).to_csv(out + "/plans.csv", index=False)
chosen = sites.loc[o.site[q > 0], ["osm_id", "name", "district", "lon", "lat", "canopy_fraction", "surface_temp_median_c"]].reset_index(drop=True)
chosen["project_type"], chosen["quantity"], chosen["cost_rp"] = o.type[q > 0].to_numpy(), q[q > 0], (o.fixed + o.unit * q)[q > 0].to_numpy()
chosen.to_csv(out + "/planned_sites_50bn.csv", index=False)
chosen.groupby("district").agg(sites=("quantity", "size"), trees=("quantity", "sum"), cost_rp=("cost_rp", "sum")).reindex(sorted(names), fill_value=0).to_csv(out + "/districts_50bn.csv")
print(d.round(3).to_string(), notes)
