"""Budget reserve, yearly funding, smaller budgets, cost of carbon and district floor
for the Rp 50 billion plan of a city (Task 9 inputs, no new model).

    python plan_costs.py REPO_EXPERIMENTS CANDIDATES UNIT_COSTS OUT

CASTOR_CONFIG names another plan configuration than that of Bandung.
"""
import json, os, sys

import numpy as np
import pandas as pd

exp, candidates, unit_costs, out = sys.argv[1:]
sys.path.insert(0, exp)
from castor_plan import allocate, allocate_fair, case, check, draw_cases, load_sites, options, prepare, totals, unit_value

config = json.load(open(os.environ.get("CASTOR_CONFIG") or os.path.join(exp, "configs/bandung_plan.json")))
sites, config, _, _ = prepare(load_sites(candidates, config), config)
o = options(sites, case(config))
value = unit_value(o, 0.5)
names = sites.district.dropna().unique()
tree = (o.type == "street_trees").to_numpy()
rng = np.random.default_rng(config["seed"])
levels = draw_cases(config, 5000, rng)
unit = {t: np.array([l[("unit_cost_rp", t)] for l in levels]) for t in config["unit_cost_rp"]}
fixed = {t: np.array([l[("site_cost_rp", t)] for l in levels]) for t in config["site_cost_rp"]}
carbon = {t: np.array([l[("unit_carbon_t", t)] for l in levels]) for t in config["unit_carbon_t"]}


def plan(budget):
    q, _ = allocate(o, value, budget)
    check(o, q, budget)
    return q


def draws(q):
    cost, c = np.zeros(len(levels)), np.zeros(len(levels))
    for t in config["unit_cost_rp"]:
        m = ((o.type == t) & (q > 0)).to_numpy()
        cost += m.sum() * fixed[t] + q[m].sum() * unit[t]
        c += q[m].sum() * carbon[t]
    return cost, c


B, rows = 50e9, []
full = plan(B)
base = float(full @ value)
# A. Reserve: the largest plan whose cost stays within the budget in a share of draws.
for share in (0.5, 0.8, 0.9):
    lo, hi = 0.0, B
    for _ in range(30):
        mid = (lo + hi) / 2
        if (draws(plan(mid))[0] <= B).mean() >= share:
            lo = mid
        else:
            hi = mid
    q = plan(lo)
    t = totals(o, q, names)
    rows.append({"share_within_budget": share, "reserve_rp": B - t["spent_rp"], "reserve_share": 1 - t["spent_rp"] / B, "trees": int(q[tree].sum()), "other_m2": int(q[~tree].sum()), "sites": t["sites"], "carbon_t": t["carbon_t"], "benefit_vs_full_plan": q @ value / base - 1})
cost, c = draws(full)
print("full plan over budget in", (cost > B).mean(), "cost 5/50/95%", np.percentile(cost, [5, 50, 95]) / 1e9)
A = pd.DataFrame(rows); A.to_csv(f"{out}/budget_reserve.csv", index=False); print(A.round(3).to_string())

# B. Years: soil work, planting and site cost in year 1, watering in years 1 and 2, feeding and pruning every year.
u = pd.read_csv(unit_costs)
group = lambda i: "watering" if i.startswith("water") else "feeding and pruning" if i.startswith(("feed", "prune", "mow")) else "planting"
B_rows = []
for k in ("low", "middle", "high"):
    parts = {}
    for t in sorted(set(o.type[full > 0])):
        m = (o.type == t).to_numpy()
        v = u[(u.case == k) & (u.project_type == t)]
        g = v.groupby(v.item_id.map(group)).cost_rp.sum().reindex(["planting", "watering", "feeding and pruning"], fill_value=0)
        assert abs(g.sum() - config["unit_cost_rp"][t][k]) < 5, (t, g.sum(), k)
        parts[t] = full[m].sum() * g, (full[m] > 0).sum() * config["site_cost_rp"][t][k]
    g, site = sum(p[0] for p in parts.values()), sum(p[1] for p in parts.values())
    for y in range(1, 11):
        B_rows.append({"case": k, "year": y, "planting_rp": (g["planting"] + site) * (y == 1), "watering_rp": g["watering"] / 2 * (y <= 2), "feeding_and_pruning_rp": g["feeding and pruning"] / 10})
Y = pd.DataFrame(B_rows); Y["total_rp"] = Y.filter(like="_rp").sum(axis=1); Y.round().to_csv(f"{out}/yearly_funding.csv", index=False)
m = Y[Y.case == "middle"].set_index("year"); print((m.drop(columns="case") / 1e9).round(2).to_string()); print(m.filter(like="_rp").sum() / 1e9)

# C and D. Smaller budgets, and rupiah per tonne of added carbon.
C = []
for b in (5e9, 10e9, 25e9, 50e9):
    q = plan(b); t = totals(o, q, names); cost, c = draws(q); r = cost / c
    C.append({"budget_rp": b, "trees": int(q[tree].sum()), "other_m2": int(q[~tree].sum()), "sites": t["sites"], "districts_served": t["districts_served"], "carbon_t": t["carbon_t"], "carbon_low": np.percentile(c, 5), "carbon_high": np.percentile(c, 95), "cooling_index_m2": t["cooling_index_m2"], "rp_per_t_carbon": t["spent_rp"] / t["carbon_t"], "rp_per_t_low": np.percentile(r, 5), "rp_per_t_high": np.percentile(r, 95), "share_over_budget": (cost > b).mean()})
C = pd.DataFrame(C); C.to_csv(f"{out}/smaller_budgets.csv", index=False); print(C.round(3).T.to_string())

# E. A minimum share for each district.
E = []
for b in (5e9, 10e9, 25e9, 50e9):
    ref = plan(b) @ value
    for f in (0, 0.3, 0.5):
        q = allocate_fair(o, value, b, f) if f else plan(b)
        check(o, q, b); t = totals(o, q, names)
        E.append({"budget_rp": b, "share_set_aside": f, "districts_served": t["districts_served"], "trees": int(q[tree].sum()), "benefit_change": q @ value / ref - 1})
E = pd.DataFrame(E); E.to_csv(f"{out}/district_share.csv", index=False); print(E.round(4).to_string())
