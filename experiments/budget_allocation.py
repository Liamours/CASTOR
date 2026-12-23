"""Task 11 (budget_allocation): compare ways to spend one budget in Bandung.

Every method gets the same sites, costs and effects (``castor_plan.options``).

    python experiments/budget_allocation.py settings ...
    python experiments/budget_allocation.py run --budget 50e9 ...   # one per budget
    python experiments/budget_allocation.py report ...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import scipy
from castor_plan import (
    allocate,
    allocate_fair,
    case,
    check,
    exact,
    exact_reduced,
    fill,
    load_sites,
    options,
    scales,
    totals,
    trade_off,
    unit_value,
)

TASK = "budget_allocation"
SEED = 20261223
BUDGETS_BN = (5, 10, 25, 50, 100, 200, 400)
WEIGHTS = tuple(np.round(np.linspace(0, 1, 11), 1))
MAIN_WEIGHT = 0.5
EXACT_SECONDS = 60
NSGA = {"population": 100, "generations": 300, "seeds": 5}
FLOOR = 0.3
FRONT_STEPS = 34  # 98 plans, about as many as the population of NSGA-II
# Paving cheap and cool, trees costly and small: cooling and carbon then disagree.
CONFLICT = {
    "street_trees": (("unit_cost_rp", "high"), ("unit_cooling", "low")),
    "depave_parking": (("unit_cost_rp", "low"), ("unit_cooling", "high")),
}


def settings(a):
    import pymoo

    d = {
        "task": TASK,
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recorded_before_results": True,
        "note": "One trial plan at Rp 50 billion, with earlier placeholder prices, had "
        "been run to test the program. No method had been compared.",
        "budgets_billion_rp": BUDGETS_BN,
        "main_score": "0.5 x cooling / full-capacity cooling + 0.5 x carbon / "
        "full-capacity carbon",
        "weights_for_trade_off": WEIGHTS,
        "exact_solver": f"HiGHS through scipy.optimize.milp, {EXACT_SECONDS} s, "
        "relative gap 1e-4",
        "published_method": {"name": "NSGA-II (pymoo)", **NSGA},
        "nsga2_note": "Run from random plans, and again with the greedy plan in "
        "the first population.",
        "hypervolume": "reference point 0, axes divided by full-capacity totals",
        "fair_variant": f"{FLOOR:.0%} of the budget split equally over districts",
        "pass_bar": [
            "score at least equal to greedy at every budget",
            "within 1% of the exact solution where the solver finishes",
            "hypervolume above NSGA-II",
            "full Bandung run under 10 minutes",
        ],
        "amendment": "The plain exact solver found no plan within 60 s at the first "
        "budgets. An exact solver on a reduced problem was added (choices that the "
        "Lagrangian bound proves cannot be optimal are removed first). A second case, "
        "where cooling and carbon conflict, was added because street trees win on "
        "both goals in the middle case. The other methods did not change. In the "
        "conflict case the trade-off curve from weights alone had a smaller "
        "hypervolume than NSGA-II at Rp 25 and 100 billion, so plans that split the "
        "budget between the two goals were added to our curve, with about as many plans "
        "(98) as the population of NSGA-II (100).",
        "conflict_case": CONFLICT,
        "seed": SEED,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "pymoo": pymoo.__version__,
        },
    }
    path = os.path.join(a.out_analyses, f"{TASK}-{a.stamp}_settings.json")
    with open(path, "w", encoding="utf8") as f:
        json.dump(d, f, indent=2, default=float)


def greedy(o, value, budget):
    """Add the project with the highest value per rupiah until money runs out."""
    return fill(o, value, budget, np.zeros(len(o), int))


def hottest(o, budget):
    """Fund sites from the highest surface temperature down, at full capacity."""
    best = (o.cooling * o.cap / o.cost).to_numpy()
    order = np.lexsort((-best, -o.surface.to_numpy()))
    q, left, taken = np.zeros(len(o), int), budget, set()
    for i in order:
        r = o.iloc[i]
        if r.site in taken:
            continue
        n = min(r.cap, int((left - r.fixed) // r.unit))
        if n < 1:
            break
        q[i] = n
        left -= r.fixed + n * r.unit
        taken.add(r.site)
    return q


def hypervolume(points):
    """Area covered by points to be maximised, from reference point (0, 0)."""
    p = np.asarray(points, float)
    p = p[np.lexsort((-p[:, 1], -p[:, 0]))]
    area, top = 0.0, 0.0
    for x, y in p:
        if y > top:
            area += x * (y - top)
            top = y
    return area


ORDER = (
    "routine care",
    "hottest areas first",
    "greedy",
    "cooling only",
    "carbon only",
    "CASTOR",
    "CASTOR, district floor",
    "exact solver",
    "exact solver, reduced",
)


def nsga2(o, budget, seed, start=None):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.core.repair import Repair
    from pymoo.operators.crossover.ux import UniformCrossover
    from pymoo.operators.mutation.bitflip import BitflipMutation
    from pymoo.optimize import minimize

    sa, sb = scales(o)
    cost = o.cost.to_numpy()
    a = (o.cooling * o.cap).to_numpy() / sa
    b = (o.carbon * o.cap).to_numpy() / sb
    site = pd.factorize(o.site)[0]
    rng = np.random.default_rng(seed)

    def fix(x):
        """Keep random selected projects while they fit; one project per site."""
        out = np.zeros_like(x)
        for k in range(len(x)):
            pick = rng.permutation(np.flatnonzero(x[k]))
            pick = pick[np.unique(site[pick], return_index=True)[1]]
            pick = rng.permutation(pick)
            pick = pick[np.cumsum(cost[pick]) <= budget]
            out[k, pick] = True
        return out

    class Budget(Repair):
        def _do(self, problem, x, **kwargs):
            return fix(x.astype(bool))

    class Plans(Problem):
        def __init__(self):
            super().__init__(n_var=len(o), n_obj=2, xl=0, xu=1, vtype=bool)

        def _evaluate(self, x, out, *args, **kwargs):
            x = x.astype(float)
            out["F"] = np.column_stack([-(x @ a), -(x @ b)])

    share = min(1.0, 1.2 * budget / cost.sum())
    first = fix(rng.random((NSGA["population"], len(o))) < share)
    if start is not None:
        first[0] = fix((start > 0)[None])[0]
    r = minimize(
        Plans(),
        NSGA2(
            pop_size=NSGA["population"],
            sampling=first,
            crossover=UniformCrossover(prob=0.9),
            mutation=BitflipMutation(prob_var=1 / len(o)),
            repair=Budget(),
            eliminate_duplicates=False,
        ),
        ("n_gen", NSGA["generations"]),
        seed=seed,
        verbose=False,
    )
    return np.atleast_2d(-r.F)


def problem(a):
    """Options for the middle case, or for the case where the two goals conflict."""
    with open(a.config, encoding="utf8") as f:
        config = json.load(f)
    level = "middle"
    if a.case == "conflict":
        level = {
            (g, t): config[g][t][end] for t, ends in CONFLICT.items() for g, end in ends
        }
    return options(load_sites(a.candidates, config), case(config, level))


def reduced(a):
    """Exact solution after removing choices that cannot be optimal."""
    o = problem(a)
    value = unit_value(o, MAIN_WEIGHT)
    t0 = time.time()
    q, bound, done, free = exact_reduced(o, value, a.budget, EXACT_SECONDS, 1e-5)
    seconds = time.time() - t0
    check(o, q, a.budget)
    row = {
        "budget_bn_rp": a.budget / 1e9,
        "case": a.case,
        "method": "exact solver, reduced",
        **totals(o, q, o.district.unique()),
        "score": float(q @ value),
        "seconds": seconds,
        "upper_bound": bound,
        "solver_finished": done,
        "free_options": free,
    }
    path = os.path.join(a.work, f"methods_{a.case}_{a.budget / 1e9:g}_reduced.csv")
    pd.DataFrame([row]).to_csv(path, index=False)
    print(row)


def front(a):
    """Trade-off curve of CASTOR with budget splits."""
    o = problem(a)
    sa, sb = scales(o)
    t0 = time.time()
    plans = trade_off(o, a.budget, FRONT_STEPS)
    seconds = time.time() - t0
    for q in plans:
        check(o, q, a.budget)
    pts = [(q @ o.cooling / sa, q @ o.carbon / sb) for q in plans]
    row = {
        "budget_bn_rp": a.budget / 1e9,
        "method": "CASTOR, budget splits",
        "seed": 0,
        "hypervolume": hypervolume(pts),
        "seconds": seconds,
    }
    path = os.path.join(a.work, f"fronts_{a.case}_{a.budget / 1e9:g}_splits.csv")
    pd.DataFrame([row]).to_csv(path, index=False)


def run(a):
    o = problem(a)
    names, budget = o.district.unique(), a.budget
    sa, sb = scales(o)
    value = unit_value(o, MAIN_WEIGHT)
    rows, front = [], []

    def add(method, q, seconds, **extra):
        check(o, q, budget)
        t = totals(o, q, names)
        t["score"] = float(q @ value)
        rows.append(
            {
                "budget_bn_rp": budget / 1e9,
                "case": a.case,
                "method": method,
                **t,
                "seconds": seconds,
                **extra,
            }
        )

    def timed(f, *x):
        t0 = time.time()
        r = f(*x)
        return r, time.time() - t0

    add("routine care", np.zeros(len(o), int), 0.0)
    add("hottest areas first", *timed(hottest, o, budget))
    add("greedy", *timed(greedy, o, value, budget))
    add("cooling only", *timed(greedy, o, unit_value(o, 1.0), budget))
    add("carbon only", *timed(greedy, o, unit_value(o, 0.0), budget))
    (q, bound), s = timed(allocate, o, value, budget)
    add("CASTOR", q, s, upper_bound=bound)
    add("CASTOR, district floor", *timed(allocate_fair, o, value, budget, FLOOR))
    (q, bound, done), s = timed(exact, o, value, budget, EXACT_SECONDS, 1e-4)
    add("exact solver", q, s, upper_bound=bound, solver_finished=done)

    for method, solve in (
        ("CASTOR", lambda v: allocate(o, v, budget, polish=False)[0]),
        ("greedy", lambda v: greedy(o, v, budget)),
    ):
        t0 = time.time()
        pts = []
        for w in WEIGHTS:
            x = solve(unit_value(o, w))
            pts.append((x @ o.cooling / sa, x @ o.carbon / sb))
        front.append((method, 0, hypervolume(pts), time.time() - t0, pts))
    start = greedy(o, value, budget)
    for seed in range(NSGA["seeds"]):
        for method, first in (("NSGA-II", None), ("NSGA-II, greedy start", start)):
            pts, s = timed(nsga2, o, budget, SEED + seed, first)
            front.append((method, seed, hypervolume(pts), s, pts.tolist()))
    tag = f"{a.case}_{budget / 1e9:g}"
    os.makedirs(a.work, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.work, f"methods_{tag}.csv"), index=False)
    f = pd.DataFrame(
        [(budget / 1e9, *r[:4]) for r in front],
        columns=["budget_bn_rp", "method", "seed", "hypervolume", "seconds"],
    )
    f.to_csv(os.path.join(a.work, f"fronts_{tag}.csv"), index=False)
    with open(os.path.join(a.work, f"points_{tag}.json"), "w") as fh:
        json.dump([(r[0], r[1], np.asarray(r[4]).tolist()) for r in front], fh)


def report(a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(kind):
        parts = []
        for path in glob.glob(os.path.join(a.work, f"{kind}_*.csv")):
            name = "conflict" if "conflict" in os.path.basename(path) else "middle"
            parts.append(pd.read_csv(path).assign(case=name))
        return pd.concat(parts, ignore_index=True)

    stem = os.path.join(a.out_analyses, f"{TASK}-{a.stamp}")
    key = ["case", "budget_bn_rp"]
    d = read("methods")
    # An exact run that stopped without a plan has no score.
    empty = d.method.str.startswith("exact") & (d.spent_rp == 0)
    d.loc[
        empty, d.columns.difference([*key, "method", "seconds", "solver_finished"])
    ] = np.nan
    rank = {m: i for i, m in enumerate(ORDER)}
    d = d.sort_values(
        [*key, "method"], key=lambda c: c.map(rank) if c.name == "method" else c
    )
    where = pd.MultiIndex.from_frame(d[key])
    exact_rows = d[d.method.str.startswith("exact") & (d.solver_finished == True)]  # noqa: E712
    best = exact_rows.groupby(key).score.max()
    bound = d.groupby(key).upper_bound.min()
    d["gap_to_exact_pct"] = 100 * (
        1 - d.score.to_numpy() / best.reindex(where).to_numpy()
    )
    d["gap_to_upper_bound_pct"] = 100 * (
        1 - d.score.to_numpy() / bound.reindex(where).to_numpy()
    )
    d.round(4).to_csv(stem + "_methods.csv", index=False)
    f = read("fronts")
    g = f.groupby([*key, "method"])
    h = g.hypervolume.agg(["mean", "min", "max"]).join(g.seconds.mean()).reset_index()
    h.round(6).to_csv(stem + "_hypervolume.csv", index=False)

    d = d[d.case == "middle"]
    s = d[d.method.isin(["hottest areas first", "greedy", "CASTOR"])]
    style = {
        "hottest areas first": ("#6e2a08", "Hottest areas first"),
        "CASTOR": ("#257de0", "CASTOR, greedy and exact solver (overlap)"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), dpi=150)
    for ax, c, label in (
        (axes[0], "cooling_index_m2", "Cooling index (m²)"),
        (axes[1], "carbon_t", "Added carbon after 10 years (t C)"),
    ):
        for m, (color, name) in style.items():
            x = s[s.method == m]
            ax.plot(x.budget_bn_rp, x[c], "-o", ms=4, lw=2, color=color, label=name)
        ax.set_xlabel("Budget (billion Rp)", color="#666666")
        ax.set_title(label, loc="left", fontsize=10, color="#191919")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(stem + "_budgets.png", bbox_inches="tight")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["settings", "run", "reduced", "front", "report"])
    p.add_argument("--case", choices=["middle", "conflict"], default="middle")
    p.add_argument("--config")
    p.add_argument("--candidates")
    p.add_argument("--budget", type=float)
    p.add_argument("--work", default=".")
    p.add_argument("--out-analyses", default=".")
    p.add_argument("--stamp", default="YYMMDD")
    a = p.parse_args()
    globals()[a.stage](a)


if __name__ == "__main__":
    main()
