"""Task 9 (end_to_end_plan): from candidate sites and a budget to a spending plan.

Reads one configuration file and one candidate table, so a new city needs new
input files only. Cooling is a relative index (InVEST cooling capacity change
times area, in m2), not a temperature. Carbon is reported separately in t C.

    python experiments/castor_plan.py --config experiments/configs/bandung_plan.json \
        --candidates bandung_candidates.csv.gz --budget 50e9 \
        --out-analyses DIR --out-inference DIR --stamp YYMMDD

``allocate`` prices money with a Lagrange multiplier: at a given price each site
takes its best project or none. Bisection finds the price that spends the budget,
and a small exact problem on the sites near break-even uses the money left over.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

TYPES = ("street_trees", "depave_parking", "green_roof")
GROUPS = ("unit_cost_rp", "site_cost_rp", "unit_cooling", "unit_carbon_t")
CORE = 400
NODES = 2000
CANOPY_DEFAULT = 0.2
FILLED_LIMIT = 0.5


def case(config, level="middle"):
    """Numbers for one case. ``level`` is low, middle, high or a dict of values."""

    def pick(group, key):
        if isinstance(level, dict) and (group, key) in level:
            return level[(group, key)]
        return config[group][key][level if isinstance(level, str) else "middle"]

    values = {g: {k: pick(g, k) for k in config[g]} for g in ("capacity", *GROUPS)}
    return {**values, "leave_out": config.get("leave_out", [])}


def load_sites(path, config):
    d = pd.read_csv(path)
    d = d[~d["district"].isin(config.get("drop_districts", []))]
    return d.reset_index(drop=True)


def prepare(sites, config):
    """Fill missing inputs with cautious values and list every value filled.

    Returns (sites, config, notes, recommend). ``recommend`` is False when too
    little is known for a spending plan.
    """
    config, notes = copy.deepcopy(config), []
    drop = set()
    for g, end in zip(GROUPS, ("high", "high", "low", "low")):
        for t in TYPES:
            v = config[g].get(t, {})
            if v.get("middle") is not None:
                continue
            if v.get(end) is None:
                drop.add(t)
                notes.append(f"{g}.{t}: no value and no range, project type left out")
                config[g][t] = {"low": 0, "middle": 0, "high": 0, "status": "missing"}
                continue
            low, high = v.get("low"), v.get("high")
            config[g][t] = {
                **v,
                "low": v[end] if low is None else low,
                "middle": v[end],
                "high": v[end] if high is None else high,
                "status": f"filled with the {end} value",
            }
            notes.append(f"{g}.{t}: middle value missing, {end} value used")
    sites = sites.copy()
    leave = sites.project_type.isin(drop)
    sites.loc[leave, "status"] = "excluded"
    sites.loc[leave, "reason"] = "project type has no price or no effect value"
    config["leave_out"] = sorted(drop)
    ok = sites.status == "unverified"
    gap = sites.canopy_fraction.isna()
    middle = sites.groupby("district").canopy_fraction.transform("median")
    sites["filled_values"] = np.where(gap, "canopy_fraction", "")
    sites["canopy_fraction"] = sites.canopy_fraction.fillna(middle)
    sites["canopy_fraction"] = sites.canopy_fraction.fillna(CANOPY_DEFAULT)
    share = float((gap & ok).sum() / max(ok.sum(), 1))
    if share > 0:
        notes.append(f"canopy_fraction: filled at {share:.1%} of eligible sites")
    effect = [config[g][t]["low"] for g in GROUPS[2:] for t in TYPES if t not in drop]
    recommend = share <= FILLED_LIMIT and len(drop) < len(TYPES) and max(effect) > 0
    if not recommend:
        notes.append("too little is known: use this as a survey list, not a plan")
    return sites, config, notes, recommend


def options(sites, p):
    """One row per possible project: capacity, cost and effect at each site."""
    c = p["capacity"]
    free = 1 - sites["canopy_fraction"].fillna(0).clip(0, 1)
    kind, area = sites["project_type"], sites["area_m2"].fillna(0)
    length = sites["length_m"].fillna(0)
    rows = []

    def add(mask, ptype, capacity):
        cap = np.floor(capacity[mask]).astype(int)
        cap = cap[cap >= 1]
        rows.append(pd.DataFrame({"site": cap.index, "type": ptype, "cap": cap.values}))

    ok = sites["status"] == "unverified"
    street = length * c["plantable_share_of_street"] * free / c["tree_spacing_m"]
    add(ok & (kind == "street_trees"), "street_trees", street)
    add(
        ok & (kind == "depave_parking"),
        "depave_parking",
        area * c["share_of_parking_area"],
    )
    add(ok & (kind == "green_roof"), "green_roof", area * c["share_of_roof_area"])
    grounds = ok & (kind == "public_grounds")
    add(
        grounds,
        "street_trees",
        area * free * c["grounds_share_for_trees"] / c["ground_per_tree_m2"],
    )
    add(grounds, "depave_parking", area * c["grounds_share_for_depaving"])
    o = pd.concat(rows, ignore_index=True)
    o = o[~o["type"].isin(p["leave_out"])].reset_index(drop=True)
    for group, name in zip(GROUPS, ("unit", "fixed", "cooling", "carbon")):
        o[name] = o["type"].map(p[group]).astype(float)
    o["cost"] = o["fixed"] + o["unit"] * o["cap"]
    o["surface"] = sites["surface_temp_median_c"].to_numpy()[o["site"]]
    o["district"] = sites["district"].to_numpy()[o["site"]]
    return o


def scales(o):
    """Full-capacity totals, used to put cooling and carbon on one scale."""
    top = o.assign(a=o.cap * o.cooling, b=o.cap * o.carbon).groupby("site")[["a", "b"]]
    a, b = top.max().sum()
    return max(a, 1e-9), max(b, 1e-9)


def unit_value(o, weight, scale=None):
    """Value per unit when cooling has ``weight`` and carbon the rest."""
    sa, sb = scale or scales(o)
    return (weight * o.cooling / sa + (1 - weight) * o.carbon / sb).to_numpy()


def exact(
    o, value, budget, time_limit=60, gap=1e-6, lower=None, upper=None, nodes=None
):
    """Integer program: quantity 0 to cap, a site cost if used, one type per site.

    ``lower`` and ``upper`` are optional tighter limits on the quantities.
    Returns (quantities, upper bound, solved to the requested gap).
    """
    from scipy.sparse import coo_array, vstack

    n = len(o)
    cap, unit = o.cap.to_numpy(float), o.unit.to_numpy() / 1e6
    fixed = o.fixed.to_numpy() / 1e6
    i = np.arange(n)
    link = coo_array(
        (np.r_[np.ones(n), -cap], (np.r_[i, i], np.r_[i, n + i])), shape=(n, 2 * n)
    )
    money = coo_array(np.r_[unit, fixed][None, :])
    code = pd.factorize(o.site)[0]
    one = coo_array((np.ones(n), (code, n + i)), shape=(code.max() + 1, 2 * n))
    lhs = vstack([link, money, one]).tocsr()
    rhs = np.r_[np.zeros(n), budget / 1e6, np.ones(code.max() + 1)]
    k = 1 / max(value.max(), 1e-30)
    lower = np.zeros(n) if lower is None else lower
    upper = cap if upper is None else upper
    r = milp(
        np.r_[-value * k, np.zeros(n)],
        constraints=LinearConstraint(lhs, -np.inf, rhs),
        bounds=Bounds(np.r_[lower, lower > 0], np.r_[upper, upper > 0]),
        integrality=np.ones(2 * n),
        options={"time_limit": time_limit, "mip_rel_gap": gap}
        | ({"node_limit": nodes} if nodes else {}),
    )
    if r.x is None:
        return np.zeros(n, int), np.inf, False
    bound = -r.mip_dual_bound / k if r.mip_dual_bound is not None else np.inf
    return np.round(r.x[:n]).astype(int), bound, r.status == 0


def exact_reduced(o, value, budget, time_limit=60, gap=1e-6):
    """The same integer program after removing choices that cannot be optimal.

    At price ``p`` per rupiah the Lagrangian gives an upper bound. If forcing a
    choice lowers that bound below a plan already found, the choice is not part of
    any better plan. What is left is small, and its optimum is the optimum of the
    full problem. Returns (quantities, upper bound, solved, free options).
    """
    start, _ = allocate(o, value, budget)
    found = float(start @ value)
    cap, cost = o.cap.to_numpy(float), o.cost.to_numpy()
    unit, fixed = o.unit.to_numpy(), o.fixed.to_numpy()
    site = pd.factorize(o.site)[0]
    gain = value * cap

    def bound_at(price):
        best = np.zeros(site.max() + 1)
        np.maximum.at(best, site, gain - price * cost)
        return best, best.sum() + price * budget

    lo, hi = 0.0, float((gain / cost).max())
    for _ in range(200):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if bound_at(a)[1] < bound_at(b)[1]:
            hi = b
        else:
            lo = a
    price = (lo + hi) / 2
    best, bound = bound_at(price)
    slack = max(bound - found, 0) + 1e-12
    margin = value - price * unit
    full = margin * np.where(margin > 0, cap, 1) - price * fixed
    upper = np.where(best[site] - full > slack, 0, cap)
    lower = np.zeros(len(o))
    # A site that must be used, with one possible type, keeps nearly all its units.
    count = np.bincount(site, weights=upper > 0)
    must = (upper > 0) & (best[site] > slack) & (count[site] == 1) & (margin > 0)
    units = np.ceil(cap - slack / np.where(must, margin, 1) - 1e-9)
    lower[must] = np.maximum(units[must], 1)
    keep = upper > 0
    q = np.zeros(len(o), int)
    q[keep], top, done = exact(
        o[keep], value[keep], budget, time_limit, gap, lower[keep], upper[keep]
    )
    if q @ value < found:
        q = start
    return q, min(top, bound), done, int((upper > lower).sum())


def spend(o, q):
    return float(((o.unit.to_numpy() * q) + o.fixed.to_numpy() * (q > 0)).sum())


def fill(o, value, budget, q):
    """Spend the money left on unused sites, best value per rupiah first."""
    q = q.copy()
    left = budget - spend(o, q)
    site, cap = o.site.to_numpy(), o.cap.to_numpy()
    unit, fixed = o.unit.to_numpy(), o.fixed.to_numpy()
    taken = set(site[q > 0])
    cheapest = (unit + fixed)[value > 0].min(initial=np.inf)
    for i in np.argsort(-value * cap / o.cost.to_numpy(), kind="stable"):
        if left < cheapest:
            break
        n = min(cap[i], int((left - fixed[i]) // unit[i]))
        if n >= 1 and value[i] > 0 and site[i] not in taken:
            q[i] = n
            left -= fixed[i] + n * unit[i]
            taken.add(site[i])
    return q


def allocate(o, value, budget, polish=True):
    """Near-optimal quantities and an upper bound on the best possible value.

    Without ``polish`` the money left over is spent site by site instead.
    """
    n = len(o)
    if n == 0 or budget <= 0:
        return np.zeros(n, int), 0.0
    cap, cost = o.cap.to_numpy(), o.cost.to_numpy()
    gain = value * cap
    site = pd.factorize(o.site)[0]

    def choose(price):
        net = gain - price * cost
        order = np.lexsort((-net, site))
        first = np.r_[True, np.diff(site[order]) > 0]
        best = order[first]
        return best[net[best] > 0], net

    lo, hi = 0.0, float((gain / cost).max()) * 1.001
    if cost[choose(0.0)[0]].sum() <= budget:
        pick, net = choose(0.0)
        q = np.zeros(n, int)
        q[pick] = cap[pick]
        return q, float(net[pick].sum())
    for _ in range(60):
        mid = (lo + hi) / 2
        if cost[choose(mid)[0]].sum() > budget:
            lo = mid
        else:
            hi = mid
    pick, net = choose(hi)
    bound = float(net[pick].sum() + hi * budget)
    q = np.zeros(n, int)
    q[pick] = cap[pick]
    q = fill(o, value, budget, q)
    if not polish:
        return q, bound
    # Reopen the sites nearest to break-even and solve them exactly. The limit is a
    # number of steps, not seconds, so every computer gives the same plan.
    near = np.argsort(np.abs(net) / cost)[:CORE]
    core = np.isin(site, site[near])
    fixed_cost = cost[(q > 0) & ~core].sum()
    sub, _, _ = exact(o[core], value[core], budget - fixed_cost, 300, 1e-4, nodes=NODES)
    trial = q.copy()
    trial[core] = sub
    if spend(o, trial) <= budget and trial @ value >= q @ value:
        q = trial
    return q, bound


def trade_off(o, budget, steps=11):
    """Plans from all carbon to all cooling: ``steps`` weights and budget splits.

    Weights alone jump between extremes when one project type wins each goal. A
    split spends part of the budget for one goal, then the rest for the other on
    the sites still free.
    """
    plans = []
    ends = {1.0: unit_value(o, 1.0), 0.0: unit_value(o, 0.0)}
    for w in np.linspace(0, 1, steps):
        plans.append(allocate(o, unit_value(o, w), budget, polish=False)[0])
        if 0 < w < 1:
            for first in ends:
                q, _ = allocate(o, ends[first], w * budget, polish=False)
                free = ~np.isin(o.site, o.site[q > 0])
                left = budget - spend(o, q)
                rest = ends[1 - first][free]
                q[free] = allocate(o[free], rest, left, polish=False)[0]
                plans.append(q)
    return plans


def allocate_fair(o, value, budget, floor):
    """As ``allocate``, after each district first gets ``floor`` of the budget
    divided by the number of districts."""
    q = np.zeros(len(o), int)
    share = floor * budget / o.district.nunique()
    for d in o.district.unique():
        m = (o.district == d).to_numpy()
        q[m] = allocate(o[m], value[m], share)[0]
    used = np.isin(o.site, o.site[q > 0])
    rest, _ = allocate(o[~used], value[~used], budget - spend(o, q))
    q[~used] = rest
    return q


def gini(x):
    x = np.sort(np.asarray(x, float))
    if x.sum() <= 0:
        return np.nan
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def totals(o, q, districts=None):
    cool, carb = q * o.cooling.to_numpy(), q * o.carbon.to_numpy()
    names = districts if districts is not None else o.district.unique()
    by = pd.Series(cool).groupby(o.district.to_numpy()).sum().reindex(names).fillna(0)
    return {
        "spent_rp": spend(o, q),
        "sites": int((q > 0).sum()),
        "cooling_index_m2": float(cool.sum()),
        "carbon_t": float(carb.sum()),
        "districts_served": int((by > 0).sum()),
        "gini_cooling": gini(by),
    }


def check(o, q, budget):
    """Raise if a plan breaks the budget, a capacity or the one-project rule."""
    if spend(o, q) > budget * (1 + 1e-9):
        raise ValueError("plan is over budget")
    if (q < 0).any() or (q > o.cap).any():
        raise ValueError("quantity is outside site capacity")
    if o.site[q > 0].duplicated().any():
        raise ValueError("a site has two projects")


def draw_cases(config, n, rng):
    """Random cases: each uncertain number follows a triangular distribution."""
    keys = [(g, k) for g in GROUPS for k in config[g]]
    out = []
    for _ in range(n):
        level = {}
        for g, k in keys:
            v = config[g][k]
            lo, mid, hi = v["low"], v["middle"], v["high"]
            level[(g, k)] = rng.triangular(lo, mid, hi) if hi > lo else mid
        out.append(level)
    return out


def sensitivity(sites, config, budget, weight):
    """Re-plan with one assumption at its low and high value."""
    rows = []
    base = options(sites, case(config))
    q, _ = allocate(base, unit_value(base, weight), budget, polish=False)
    ref = totals(base, q)
    for g in ("capacity", *GROUPS):
        for k in config[g]:
            for end in ("low", "high"):
                o = options(sites, case(config, {(g, k): config[g][k][end]}))
                x, _ = allocate(o, unit_value(o, weight), budget, polish=False)
                t = totals(o, x)
                rows.append(
                    {
                        "assumption": f"{g}.{k}",
                        "status": config[g][k]["status"],
                        "case": end,
                        "cooling_change": t["cooling_index_m2"]
                        / ref["cooling_index_m2"]
                        - 1,
                        "carbon_change": t["carbon_t"] / max(ref["carbon_t"], 1e-9) - 1,
                    }
                )
    return pd.DataFrame(rows)


def plan_map(sites, plan, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color = {
        "street_trees": "#257de0",
        "depave_parking": "#d9730d",
        "green_roof": "#6e2a08",
    }
    name = {
        "street_trees": "Street trees",
        "depave_parking": "Paving replaced",
        "green_roof": "Green roof",
    }
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
    ax.scatter(sites.lon, sites.lat, s=1, color="#d9d9d9", lw=0, label="Not selected")
    for t in TYPES:
        s = plan[plan.project_type == t]
        if len(s):
            label = f"{name[t]} ({len(s):,} sites)"
            ax.scatter(s.lon, s.lat, s=6, color=color[t], lw=0, label=label)
    ax.set_aspect(1 / np.cos(np.radians(sites.lat.mean())))
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=10, color="#191919")
    ax.legend(frameon=False, fontsize=8, markerscale=2, loc="lower left")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--candidates", required=True)
    p.add_argument("--budget", type=float, required=True, help="rupiah")
    p.add_argument("--cooling-weight", type=float, default=0.5)
    p.add_argument("--district-floor", type=float, default=0.0)
    p.add_argument("--draws", type=int, default=500)
    p.add_argument("--out-analyses", required=True)
    p.add_argument("--out-inference", required=True)
    p.add_argument("--stamp", required=True)
    a = p.parse_args()
    t0 = time.time()
    with open(a.config, encoding="utf8") as f:
        config = json.load(f)
    sites, config, notes, recommend = prepare(load_sites(a.candidates, config), config)
    o = options(sites, case(config))
    value = unit_value(o, a.cooling_weight)
    if a.district_floor > 0:
        q = allocate_fair(o, value, a.budget, a.district_floor)
    else:
        q, _ = allocate(o, value, a.budget)
    check(o, q, a.budget)
    t_plan = time.time() - t0

    used = q > 0
    keep = ["osm_id", "name", "district", "lon", "lat", "surface_temp_median_c"]
    keep.append("filled_values")
    plan = sites.loc[o.site[used], keep].reset_index(drop=True)
    plan.insert(3, "project_type", o.type[used].to_numpy())
    plan["quantity"] = q[used]
    plan["unit"] = plan.project_type.map(config["units"])
    x = o[used]
    plan["cost_rp"] = (x.fixed + x.unit * q[used]).round().to_numpy()
    plan["cooling_index_m2"] = (x.cooling * q[used]).to_numpy()
    plan["carbon_t"] = (x.carbon * q[used]).to_numpy()

    rng = np.random.default_rng(config["seed"])
    sims = []
    for level in draw_cases(config, a.draws, rng):
        c = case(config, level)
        cool = x.type.map(c["unit_cooling"]).to_numpy() * q[used]
        carb = x.type.map(c["unit_carbon_t"]).to_numpy() * q[used]
        cost = x.type.map(c["site_cost_rp"]) + x.type.map(c["unit_cost_rp"]) * q[used]
        sims.append((cool.sum(), carb.sum(), cost.sum()))
        for col, v in (("_c", cool), ("_k", carb)):
            plan[f"{col}{len(sims)}"] = v
    names = sites.district.dropna().unique()
    g = plan.groupby("district")
    district = pd.DataFrame(index=sorted(names))
    for t in TYPES:
        s = plan[plan.project_type == t].groupby("district").quantity.sum()
        district[f"{t}_quantity"] = s
    for c in ("cost_rp", "cooling_index_m2", "carbon_t"):
        district[c] = g[c].sum()
    for col, label in (("_c", "cooling_index_m2"), ("_k", "carbon_t")):
        cols = [f"{col}{i + 1}" for i in range(a.draws)]
        s = g[cols].sum()
        district[label + "_low"] = s.quantile(0.05, axis=1)
        district[label + "_high"] = s.quantile(0.95, axis=1)
    district = district.fillna(0)
    district["change_from_routine_care"] = "same as shown: routine care adds nothing"
    plan = plan[[c for c in plan.columns if not c.startswith("_")]]

    stem = os.path.join(a.out_analyses, f"end_to_end_plan-{a.stamp}")
    os.makedirs(a.out_inference, exist_ok=True)
    plan.round(4).to_csv(os.path.join(a.out_inference, "plan.csv"), index=False)
    out = sites[sites.status == "excluded"][["osm_id", "project_type", "reason"]]
    small = sites[(sites.status == "unverified") & ~sites.index.isin(o.site)]
    small = small[["osm_id", "project_type"]].assign(reason="no room for one unit")
    pd.concat([out, small]).to_csv(
        os.path.join(a.out_inference, "excluded_sites.csv"), index=False
    )
    district.round(3).to_csv(stem + "_districts.csv", index_label="district")
    s = sensitivity(sites, config, a.budget, a.cooling_weight)
    s["largest"] = s[["cooling_change", "carbon_change"]].abs().max(axis=1)
    s.sort_values("largest", ascending=False).round(4).to_csv(
        stem + "_assumptions.csv", index=False
    )
    sims = np.array(sims)
    lo, hi = np.percentile(sims, [5, 95], axis=0)
    t = totals(o, q, names)
    summary = {
        "city": config["city"],
        "budget_rp": a.budget,
        "cooling_weight": a.cooling_weight,
        "district_floor": a.district_floor,
        "seed": config["seed"],
        **t,
        "money_left_rp": a.budget - t["spent_rp"],
        "quantity": {k: int(q[(o.type == k).to_numpy()].sum()) for k in TYPES},
        "cooling_low_high": [lo[0], hi[0]],
        "carbon_low_high": [lo[1], hi[1]],
        "cost_low_high_rp": [lo[2], hi[2]],
        "share_of_draws_over_budget": float((sims[:, 2] > a.budget).mean()),
        "recommendation": "spending plan" if recommend else "survey list only",
        "filled_inputs": notes,
        "sites_excluded": int(len(out)),
        "sites_too_small": int(len(small)),
        "seconds_to_plan": round(t_plan, 2),
        "seconds_total": round(time.time() - t0, 1),
    }
    with open(stem + "_summary.json", "w", encoding="utf8") as f:
        json.dump(summary, f, indent=2)
    plan_map(
        sites[sites.status == "unverified"],
        plan,
        stem + "_map.png",
        f"Planned projects, {config['city'].capitalize()}, "
        f"budget Rp {a.budget / 1e9:,.0f} billion",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
