"""How the Rp 50 billion plan of a city changes when conditions change (Task 9 inputs, no new model).

    python changing_conditions.py REPO_EXPERIMENTS CANDIDATES UNIT_COSTS OUT

CASTOR_CONFIG names another plan configuration. It may hold ``local_event`` and ``cooling_c`` (°C x hectare
per 1,000 trees and per 1,000 m2).
"""
import copy, json, os, sys

import numpy as np
import pandas as pd

exp, candidates, unit_costs, out = sys.argv[1:]
sys.path.insert(0, exp)
from castor_plan import allocate, case, check, load_sites, options, prepare, scales, totals, unit_value

B = 50e9
raw = json.load(open(os.environ.get("CASTOR_CONFIG") or os.path.join(exp, "configs/bandung_plan.json")))
u = pd.read_csv(unit_costs)
u = u[(u.project_type == "street_trees") & (u.case == "middle")]
water = u[u.item_id.str.startswith("water")].cost_rp.sum() / 2  # one dry season, per tree
assert 0 < water < raw["unit_cost_rp"]["street_trees"]["middle"]


def world(tree_effect=1.0, seasons=2, drop=(), cooling=None, lost_sites=(), weak_districts=None):
    """Sites and values after an event; returns options, unit values and district names."""
    c = copy.deepcopy(raw)
    c["drop_districts"] = list(drop)
    c["unit_cost_rp"]["street_trees"]["middle"] += water * (seasons - 2)
    if weak_districts is None:
        for g in ("unit_cooling", "unit_carbon_t"):
            c[g]["street_trees"]["middle"] *= tree_effect
    for t, v in (cooling or {}).items():
        c["unit_cooling"][t]["middle"] = v
    s, c, _, _ = prepare(load_sites(candidates, c), c)
    # The site list is renumbered when a district is dropped; keep one key for a site.
    o = options(s, case(c))
    o["key"] = s.osm_id.to_numpy()[o.site]
    if len(lost_sites):
        assert set(lost_sites) <= set(s.osm_id), "a lost site is not in the candidate file"
        o = o[~o.key.isin(set(lost_sites))].reset_index(drop=True)
    if weak_districts is not None:
        assert set(weak_districts) <= set(s.district), "unknown district"
        weak = (o.district.isin(weak_districts) & (o.type == "street_trees")).to_numpy()
        o.loc[weak, ["cooling", "carbon"]] *= tree_effect
    return o, s.district.dropna().unique()


o0, names = world()
S = scales(o0)  # one scale for all worlds, so the scores can be compared
q0, _ = allocate(o0, unit_value(o0, 0.5, S), B)
check(o0, q0, B)
old = pd.Series(q0, index=pd.MultiIndex.from_frame(o0[["key", "type"]]))
old = old[old > 0]
order = (unit_value(o0, 0.5, S) * o0.cap / o0.cost).set_axis(pd.MultiIndex.from_frame(o0[["key", "type"]]))[old.index].sort_values(ascending=False).index


def keep(o):
    """Continue with the old list in its old order until the money is spent."""
    at = pd.Series(np.arange(len(o)), index=pd.MultiIndex.from_frame(o[["key", "type"]]))
    q, left = np.zeros(len(o), int), B
    for k in order:
        if k in at.index:
            i = at[k]
            n = min(old[k], int((left - o.fixed[i]) // o.unit[i]))
            if n > 0:
                q[i], left = n, left - o.fixed[i] - o.unit[i] * n
    return q


top = totals(o0, q0, names)
spent = pd.Series(o0.unit * q0 + o0.fixed * (q0 > 0)).groupby(o0.district).sum()
burnt = spent.idxmax()
print("largest district", burnt, round(spent.max() / 1e9, 2), "bn; one dry season of watering", round(water), "Rp per tree")
worlds = {
    "no change": {},
    "drought or haze: more trees die, one more dry season of watering": dict(tree_effect=0.6, seasons=3),
    "wetter years: one dry season of watering less": dict(seasons=1),
    f"fire: all sites in {burnt} are lost": dict(drop=[burnt]),
}
event = dict(raw.get("local_event") or {})
if event:
    worlds["local event: " + event.pop("name")] = event
# The first °C values of Bandung are the default. A city without usable °C values sets null.
celsius = raw.get("cooling_c", {"street_trees": 1.62, "depave_parking": 0.28})
if celsius:
    worlds["effect from our °C model instead of InVEST"] = dict(cooling={"green_roof": 0.0} | {t: v * 1e-3 * 1e4 for t, v in celsius.items()})
rows = []
for name, w in worlds.items():
    o, _ = world(**w)
    s = scales(o) if "cooling" in w else S
    v = unit_value(o, 0.5, s)
    new, _ = allocate(o, v, B)
    for how, q in (("old list continued", keep(o)), ("planned again", new)):
        check(o, q, B)
        t = totals(o, q, names)
        same = set(o.key[q > 0]) & set(old.index.get_level_values(0))
        rows.append({"condition": name, "plan": how, "trees": int(q[o.type == "street_trees"].sum()), "other_m2": int(q[o.type != "street_trees"].sum()), "sites": t["sites"], "districts_served": t["districts_served"], "spent_bn": t["spent_rp"] / 1e9, "carbon_t": t["carbon_t"], "score": q @ v, "sites_kept_from_old_plan": len(same)})
d = pd.DataFrame(rows)
d["score_vs_no_change"] = d.score / d.score[1] - 1
d.loc[d.condition.str.startswith("effect"), "score_vs_no_change"] = np.nan  # another scale
d["gain_of_planning_again"] = d.groupby("condition").score.transform(lambda x: x.iloc[1] / x.iloc[0] - 1)
d.to_csv(f"{out}/conditions.csv", index=False, float_format="%.6g")
pd.set_option("display.width", 250)
print(d.round(4).to_string())

# A new project type: how much more cooling per rupiah it needs before it enters the plan.
E = []
for t in ("depave_parking", "green_roof"):
    for f in (1, 5, 10, 15, 16, 17, 18, 19, 20, 40, 60, 70, 80, 90, 100):
        o, _ = world(cooling={t: raw["unit_cooling"][t]["middle"] * f})
        q, _ = allocate(o, unit_value(o, 0.5, S), B)
        check(o, q, B)
        m = (o.type == t).to_numpy()
        E.append({"type": t, "cooling_factor": f, "m2": int(q[m].sum()), "share_of_budget": float((o.unit * q + o.fixed * (q > 0))[m].sum() / B), "trees": int(q[~m].sum())})
E = pd.DataFrame(E)
E.to_csv(f"{out}/new_type.csv", index=False, float_format="%.6g")
print(E.round(3).to_string())
