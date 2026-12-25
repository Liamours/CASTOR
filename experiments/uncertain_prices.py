"""Fixed plans against a staged plan under uncertain prices (experiments/uncertain_prices-261225.md).

    python uncertain_prices.py REPO_EXPERIMENTS CANDIDATES OUT [DRAWS]

CASTOR_CONFIG names another plan configuration than that of Bandung.
"""
import json, os, sys

import numpy as np
import pandas as pd

exp, candidates, out, *n = sys.argv[1:]
sys.path.insert(0, exp)
from castor_plan import allocate, case, draw_cases, load_sites, options, prepare, unit_value

B, N = 50e9, int(n[0]) if n else 500
config = json.load(open(os.environ.get("CASTOR_CONFIG") or os.path.join(exp, "configs/bandung_plan.json")))
sites, config, _, _ = prepare(load_sites(candidates, config), config)
o = options(sites, case(config))
value = unit_value(o, 0.5)
site = o.site.to_numpy()


def priced(price):
    """The same options at other prices; ``price`` gives (group, type) -> rupiah."""
    unit = o.type.map(lambda t: price("unit_cost_rp", t)).to_numpy(float)
    fixed = o.type.map(lambda t: price("site_cost_rp", t)).to_numpy(float)
    return o.assign(unit=unit, fixed=fixed, cost=fixed + unit * o.cap)


def cost(p, q):
    return float(p.unit @ q + p.fixed @ (q > 0))


def plan(p, budget, free=None):
    if free is None:
        return allocate(p, value, budget)[0]
    q = np.zeros(len(p), int)
    q[free] = allocate(p[free].reset_index(drop=True), value[free], budget)[0]
    return q


levels = draw_cases(config, 5000, np.random.default_rng(config["seed"]))
at = [lambda g, t, l=l: l[(g, t)] for l in levels]
high = priced(lambda g, t: config[g][t]["high"])
trees = (o.type == "street_trees").to_numpy()


def all_costs(q):
    u, f = np.zeros(len(levels)), np.zeros(len(levels))
    for t in config["unit_cost_rp"]:
        m = (o.type == t).to_numpy()
        u += q[m].sum() * np.array([l[("unit_cost_rp", t)] for l in levels])
        f += (q[m] > 0).sum() * np.array([l[("site_cost_rp", t)] for l in levels])
    return u + f


lo, hi = 0.0, B
for _ in range(30):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if (all_costs(plan(o, mid)) <= B).mean() >= 0.8 else (lo, mid)
fixed = {"1 full plan, no reserve": plan(o, B), "2 fixed plan, 80% reserve": plan(o, lo), "3 robust, highest prices": plan(high, B)}
order = [i for i in np.argsort(-value * o.cap / o.cost, kind="stable")]
seen, listed = set(), []
for i in order:  # one ranked list at middle prices, one project per site
    if site[i] not in seen:
        seen.add(site[i])
        listed.append(i)
listed = np.array(listed)


def ranked(p):
    """Follow the list at the true prices until the money is spent."""
    spent = np.cumsum(p.cost.to_numpy()[listed])
    k = int(np.searchsorted(spent, B, side="right"))
    q = np.zeros(len(p), int)
    q[listed[:k]] = p.cap.to_numpy()[listed[:k]]
    return q


first = {s: plan(high, s * B) for s in (0.1, 0.2, 0.3)}
rows = []
for k in range(N):
    p = priced(at[k])
    plans = dict(fixed)
    for s, q1 in first.items():
        assert cost(p, q1) <= s * B + 1
        free = ~np.isin(site, site[q1 > 0])
        plans[f"4 staged, first {s:.0%}"] = q1 + plan(p, B - cost(p, q1), free)
    plans["ranked list until the money is spent"] = ranked(p)
    plans["5 limit, prices known"] = plan(p, B)
    for m, q in plans.items():
        c = cost(p, q)
        assert np.bincount(site[q > 0]).max() <= 1 and (q <= o.cap).all()
        rows.append({"draw": k, "method": m, "score": q @ value, "cost_rp": c, "over_budget": c > B + 1, "trees": q[trees].sum(), "other_m2": q[~trees].sum()})
d = pd.DataFrame(rows)
g = d.groupby("method")
t = pd.DataFrame({"mean_score": g.score.mean(), "score_low_5": g.score.quantile(0.05), "share_over_budget": g.over_budget.mean(), "worst_cost_bn": g.cost_rp.max() / 1e9, "mean_unspent_bn": g.cost_rp.apply(lambda c: (B - c).clip(0).mean() / 1e9), "mean_trees": g.trees.mean(), "trees_low_5": g.trees.quantile(0.05), "trees_high_95": g.trees.quantile(0.95), "draws_with_other_types": g.other_m2.apply(lambda x: (x > 0).mean())})
t["vs_reserve_plan"] = t.mean_score / t.mean_score["2 fixed plan, 80% reserve"] - 1
t["vs_limit"] = t.mean_score / t.mean_score["5 limit, prices known"] - 1
t.to_csv(out + "/uncertain_prices.csv", float_format="%.6g")
print(N, "draws"); print(t.round(3).T.to_string())
