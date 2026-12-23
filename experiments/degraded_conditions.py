"""Task 10 (degraded_conditions): how a plan holds up when inputs are missing or wrong.

Two ways of working are compared in each case:

* ``original``: keep the Task 9 plan. Refused sites are skipped, and sites are
  built in planned order until the money runs out.
* ``CASTOR``: fill missing inputs with labelled, cautious values, rank every
  eligible site, and move to the next site on the list when one is refused, turns
  out smaller or the money allows more.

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
        "pass_bar": "no crash, no overspending, every filled value labelled, and "
        "the largest loss of CASTOR below the largest loss of the original plan",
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


def build(todo, truth, value, budget, blocked, limit):
    """Carry out projects in order. ``limit`` is the planned quantity per project.

    Money is checked before each site, so a plan can never overspend.
    """
    left, taken, built = budget, set(), set()
    unit, fixed = truth.unit.to_numpy(), truth.fixed.to_numpy()
    cap, site = truth.cap.to_numpy(), truth.site.to_numpy()
    cooling, carbon = truth.cooling.to_numpy(), truth.carbon.to_numpy()
    where = {k: i for i, k in enumerate(zip(truth.site, truth.type))}
    cheapest = (unit + fixed).min()
    total = np.zeros(3)
    for key, planned in zip(todo, limit):
        if left < cheapest:
            break
        i = where.get(key)
        if i is None or key[0] in blocked or key[0] in taken:
            continue
        n = min(cap[i], planned, int((left - fixed[i]) // unit[i]))
        if n < 1:
            continue
        left -= fixed[i] + n * unit[i]
        total += n * np.array([value[i], cooling[i], carbon[i]])
        taken.add(site[i])
        built.add(key)
    return {
        "score": total[0],
        "cooling": total[1],
        "carbon": total[2],
        "spent": budget - left,
        "built": built,
    }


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
    order = ranked(seen, unit_value(seen, WEIGHT))
    keys = list(zip(order.site, order.type))
    new = build(keys, truth, value, BUDGET, blocked, order.cap)
    old = build(base["keys"], truth, value, BUDGET, blocked, base["quantity"])
    free = ~truth.site.isin(blocked).to_numpy()
    q, _ = allocate(truth[free], value[free], BUDGET, polish=False)
    best = max(float(q @ value[free]), new["score"], old["score"])
    r = {"best_score": best}
    for name, x in (("castor", new), ("original", old)):
        r[f"{name}_loss"] = 1 - x["score"] / best
        r[f"{name}_cooling_change"] = x["cooling"] / base["cooling"] - 1
        r[f"{name}_carbon_change"] = x["carbon"] / base["carbon"] - 1
        r[f"{name}_money_left_rp"] = BUDGET - x["spent"]
        r[f"{name}_projects_unchanged"] = len(x["built"] & set(base["keys"])) / len(
            base["keys"]
        )
    r["overspent"] = max(new["spent"], old["spent"]) > BUDGET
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
    base = {
        "keys": list(zip(chosen.site, chosen.type)),
        "quantity": chosen.q.to_numpy(),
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
    t.insert(1, "castor_loss_worst", g.castor_loss.max())
    t.insert(2, "original_loss_mean", t.pop("original_loss"))
    t.insert(3, "original_loss_worst", g.original_loss.max())
    t["overspent"] = g.overspent.any()
    t["recommendation"] = g.recommendation.first()
    t["filled_inputs"] = g.filled_inputs.first()
    t.rename(columns={"castor_loss": "castor_loss_mean"}).round(4).to_csv(
        stem + "_cases.csv"
    )
    pd.Series(ACTIONS, name="action").rename_axis("missing_input").to_csv(
        stem + "_actions.csv"
    )
    print(t.iloc[:, :8].round(3).to_string())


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
