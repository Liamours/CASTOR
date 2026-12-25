"""Task 10 (degraded_conditions): how a plan holds up when inputs are missing or wrong.

Three methods are compared in each case:

* ``allocator``: fill missing inputs with labelled, cautious values and run the
  Task 9 allocator. After refusals and with money left, run it again.
* ``list``: the same filled values, one ranked list of all eligible sites.
* ``original``: the Task 9 plan made before the case, then the ranked list of the
  sites it did not use.
* ``no_reserve``: the Task 9 plan alone. It may not replace a refused site.

The first three may replace a refused site and spend the money left by the same rules.

Loss is the share of the best possible score that is missed. The best possible
score is a new plan made with full knowledge of the case. The planner never sees
that knowledge: a missing price is filled with the high end of its range, and
effects keep their middle value.

    python experiments/degraded_conditions.py settings ...
    python experiments/degraded_conditions.py run ...
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import time

import numpy as np
import pandas as pd
from castor_plan import (
    FILLED_LIMIT,
    allocate,
    case,
    load_sites,
    options,
    prepare,
    spend,
    unit_value,
)

TASK = "degraded_conditions"
SEED = 20261223
BUDGET = 50e9
WEIGHT = 0.5
DRAWS = 30
METHODS = ("allocator", "list", "original", "no_reserve")
# Each case changes the true world, what the planner can see, or both.
CASES = {
    "no change": {},
    "images missing for 30% of sites": {"hide_canopy": 0.3},
    "images missing for all sites": {"hide_canopy": 1.0},
    "10% of sites refused": {"refuse": 0.1},
    "30% of sites refused": {"refuse": 0.3},
    "50% of sites refused": {"refuse": 0.5},
    "tree price missing, truly high": {"cost": {"street_trees": "high"}},
    "tree price missing, truly low": {"cost": {"street_trees": "low"}},
    "all prices missing, truly high": {
        "cost": {"street_trees": "high", "depave_parking": "high", "green_roof": "high"}
    },
    "tree cooling and carbon halved": {"effect": {"street_trees": 0.5}},
    "tree cooling and carbon doubled": {"effect": {"street_trees": 2.0}},
    "tree effect halved, other effects doubled": {
        "effect": {"street_trees": 0.5, "depave_parking": 2.0, "green_roof": 2.0}
    },
    "tree effect halved, tree price high, others doubled and cheap": {
        "cost": {"street_trees": "high", "depave_parking": "low", "green_roof": "low"},
        "effect": {"street_trees": 0.5, "depave_parking": 2.0, "green_roof": 2.0},
    },
    "all cooling and carbon halved": {
        "effect": {"street_trees": 0.5, "depave_parking": 0.5, "green_roof": 0.5}
    },
    "planting 3 years late": {"effect": {"street_trees": 0.55}},
    "high tree mortality": {"effect": {"street_trees": 0.6}},
    "no air temperature measurements": {},
    "30% refused, tree price high": {
        "refuse": 0.3,
        "cost": {"street_trees": "high"},
    },
    "50% refused, no images, tree price high, high mortality": {
        "refuse": 0.5,
        "hide_canopy": 1.0,
        "cost": {"street_trees": "high"},
        "effect": {"street_trees": 0.6},
    },
}
ACTIONS = {
    "surface temperature or canopy": "Fill canopy with the district median, or the "
    "city's middle value 0.2 when no district value exists. Label it. Check the "
    "site before signing.",
    "price": "Plan with the high end of the price range. Label it. Update the "
    "ranking after the first tender.",
    "site access": "Skip the site and take the next one on the ranked list.",
    "effect of a project type": "Keep the middle value and report the low and high "
    "result. The ranking changes only if the order of project types changes.",
    "air temperature measurements": "Report cooling as a relative index, never in °C.",
}
NO_RECOMMENDATION = [
    "A project type has neither a price nor a price range.",
    "The low estimate of both cooling and carbon is zero for every project type.",
    f"More than {FILLED_LIMIT:.0%} of the eligible sites have a filled canopy value: "
    "CASTOR then gives a survey list, not a spending plan.",
]


def settings(a):
    d = {
        "task": TASK,
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recorded_before_results": True,
        "budget_rp": BUDGET,
        "cooling_weight": WEIGHT,
        "random_draws_per_case": DRAWS,
        "cases": CASES,
        "actions": ACTIONS,
        "no_recommendation_when": NO_RECOMMENDATION,
        "assumptions": {
            "planting 3 years late": "tree effect x 0.55 at year 10 (assumption, "
            "from the ratio of 7 to 10 years of growth)",
            "high tree mortality": "tree effect x 0.6 (assumption, 12.1% loss per "
            "year in years 1-5 instead of 7%, and more after)",
        },
        "amendment": "A first run let the planner see true prices and effects, which "
        "made its loss zero by design. Results were discarded; the planner now sees "
        "only filled values. Two cases against trees were added at the same time.",
        "second_amendment": "Results of the version of 23 December were known: it "
        "ran the ranked list as CASTOR, and the original plan could not replace a "
        "refused site. Now the Task 9 allocator runs too, and all three methods "
        "replace sites and spend the money left by the same rules.",
        "third_amendment": "25 December: rerun on the plan that counts residents. "
        "Cases, draws and rules are unchanged. The plan without a reserve list was "
        "added to show what the list is worth.",
        "pass_bar": "no crash, no overspending, every filled value labelled; the "
        "largest loss of each method is reported, whichever is smallest",
        "seed": SEED,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    path = os.path.join(a.out_analyses, f"{TASK}-{a.stamp}_settings.json")
    with open(path, "w", encoding="utf8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)


def true_world(config, change):
    """Configuration with the true prices and effects of a case."""
    c = copy.deepcopy(config)
    for t, end in change.get("cost", {}).items():
        c["unit_cost_rp"][t]["middle"] = c["unit_cost_rp"][t][end]
    for t, factor in change.get("effect", {}).items():
        for g in ("unit_cooling", "unit_carbon_t"):
            c[g][t]["middle"] *= factor
    return c


def seen_world(sites, config, change, hidden):
    """What the planner knows: hidden canopy and missing prices are gaps."""
    s, c = sites.copy(), copy.deepcopy(config)
    s.loc[hidden, "canopy_fraction"] = np.nan
    for t in change.get("cost", {}):
        c["unit_cost_rp"][t]["middle"] = None
    return prepare(s, c)


def ranked(o, value):
    gain = value * o.cap.to_numpy() / o.cost.to_numpy()
    return o.assign(rank=gain).sort_values("rank", ascending=False)


class Build:
    """Money, sites and totals while projects are carried out one by one.

    Every method follows the same rules: a refusal is learned by asking, money is
    checked at the true price, and the next site on the list replaces a site that
    fails. A plan can never overspend.
    """

    def __init__(self, truth, value, blocked, budget):
        self.truth, self.value, self.blocked = truth, value, blocked
        self.left, self.total = budget, np.zeros(3)
        self.where = {k: i for i, k in enumerate(zip(truth.site, truth.type))}
        self.cheapest = float((truth.unit + truth.fixed).min())
        self.closed, self.tried, self.built = set(), set(), set()
        names = ("unit", "fixed", "cap", "cooling", "carbon")
        self.col = {n: truth[n].to_numpy() for n in names}

    def carry_out(self, keys, limit):
        """Go down a list. ``limit`` is the planned quantity per project."""
        c = self.col
        for key, planned in zip(keys, limit):
            if self.left < self.cheapest:
                break
            if key in self.tried or key[0] in self.closed:
                continue
            self.tried.add(key)
            if key[0] in self.blocked:
                self.closed.add(key[0])
                continue
            i = self.where.get(key)
            if i is None:
                continue
            n = min(
                c["cap"][i], planned, int((self.left - c["fixed"][i]) // c["unit"][i])
            )
            if n < 1:
                continue
            self.left -= c["fixed"][i] + n * c["unit"][i]
            self.total += n * np.array([self.value[i], c["cooling"][i], c["carbon"][i]])
            self.closed.add(key[0])
            self.built.add(key)
        return self


def replan(seen, value, b):
    """Allocator: plan, carry out, then plan again with the money that is left.

    Each new plan leaves out the sites already built, refused or found too small.
    Money that the allocator cannot place goes down the ranked list, as in the
    other methods.
    """
    keys = np.fromiter(zip(seen.site, seen.type), dtype=object, count=len(seen))
    while b.left >= b.cheapest:
        free = np.array([k not in b.tried and k[0] not in b.closed for k in keys])
        q, _ = allocate(seen[free], value[free], b.left)
        if not q.any():
            break
        o = ranked(seen[free][q > 0].assign(q=q[q > 0]), value[free][q > 0])
        b.carry_out(zip(o.site, o.type), o.q)
    o = ranked(seen, value)
    return b.carry_out(zip(o.site, o.type), o.cap)


def one(config, sites, base, change, rng):
    unverified = np.flatnonzero(sites.status == "unverified")
    n = int(round(change.get("refuse", 0) * len(unverified)))
    blocked = set(rng.choice(unverified, n, replace=False)) if n else set()
    hide = change.get("hide_canopy", 0)
    hidden = rng.random(len(sites)) < hide
    truth_config = true_world(config, change)
    truth = options(sites, case(truth_config))
    value = unit_value(truth, WEIGHT)

    seen_sites, seen_config, notes, recommend = seen_world(
        sites, config, change, hidden
    )
    seen = options(seen_sites, case(seen_config))
    seen_value = unit_value(seen, WEIGHT)
    order = ranked(seen, seen_value)
    world = (truth, value, blocked, BUDGET)
    methods = {
        "allocator": replan(seen, seen_value, Build(*world)),
        "list": Build(*world).carry_out(zip(order.site, order.type), order.cap),
        "original": Build(*world)
        .carry_out(base["keys"], base["quantity"])
        .carry_out(base["reserve_keys"], base["reserve_quantity"]),
        "no_reserve": Build(*world).carry_out(base["keys"], base["quantity"]),
    }
    free = ~truth.site.isin(blocked).to_numpy()
    q, _ = allocate(truth[free], value[free], BUDGET)
    best = max(float(q @ value[free]), *(x.total[0] for x in methods.values()))
    r = {"best_score": best}
    for name, x in methods.items():
        r[f"{name}_loss"] = 1 - x.total[0] / best
        r[f"{name}_cooling_change"] = x.total[1] / base["cooling"] - 1
        r[f"{name}_carbon_change"] = x.total[2] / base["carbon"] - 1
        r[f"{name}_money_left_rp"] = x.left
        r[f"{name}_projects_unchanged"] = len(x.built & set(base["keys"])) / len(
            base["keys"]
        )
    r["overspent"] = min(x.left for x in methods.values()) < 0
    r["recommendation"] = "spending plan" if recommend else "survey list only"
    r["filled_inputs"] = "; ".join(notes)
    return r


def run(a):
    with open(a.config, encoding="utf8") as f:
        config = json.load(f)
    sites = load_sites(a.candidates, config)
    o = options(sites, case(config))
    value = unit_value(o, WEIGHT)
    q, _ = allocate(o, value, BUDGET)
    chosen = ranked(o[q > 0].assign(q=q[q > 0]), value[q > 0])
    reserve = ranked(o, value)
    base = {
        "keys": list(zip(chosen.site, chosen.type)),
        "quantity": chosen.q.to_numpy(),
        "reserve_keys": list(zip(reserve.site, reserve.type)),
        "reserve_quantity": reserve.cap.to_numpy(),
        "cooling": float(q @ o.cooling),
        "carbon": float(q @ o.carbon),
    }
    assert spend(o, q) <= BUDGET
    rows = []
    for name, change in CASES.items():
        random = "refuse" in change or 0 < change.get("hide_canopy", 0) < 1
        for k in range(DRAWS if random else 1):
            r = one(config, sites, base, change, np.random.default_rng([SEED, k]))
            rows.append({"case": name, "draw": k, **r})
        print(time.strftime("%H:%M:%S"), name, flush=True)
    d = pd.DataFrame(rows)
    stem = os.path.join(a.out_analyses, f"{TASK}-{a.stamp}")
    d.round(5).to_csv(stem + "_draws.csv", index=False)
    g = d.groupby("case", sort=False)
    t = g.mean(numeric_only=True).drop(columns=["draw", "best_score", "overspent"])
    for n, m in enumerate(METHODS):
        t.insert(2 * n, f"{m}_loss_mean", t.pop(f"{m}_loss"))
        t.insert(2 * n + 1, f"{m}_loss_worst", g[f"{m}_loss"].max())
    t["overspent"] = g.overspent.any()
    t["recommendation"] = g.recommendation.first()
    t["filled_inputs"] = g.filled_inputs.first()
    t.round(4).to_csv(stem + "_cases.csv")
    pd.Series(ACTIONS, name="action").rename_axis("missing_input").to_csv(
        stem + "_actions.csv"
    )
    print(t.iloc[:, :2 * len(METHODS)].round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stage", choices=["settings", "run"])
    p.add_argument("--config")
    p.add_argument("--candidates")
    p.add_argument("--out-analyses", required=True)
    p.add_argument("--stamp", required=True)
    a = p.parse_args()
    globals()[a.stage](a)


if __name__ == "__main__":
    main()
