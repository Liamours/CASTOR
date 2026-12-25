"""All plan predictions of one city with the same program and settings as Bandung.

    python experiments/run_city.py --city CITY --reading main --root DIR --work DIR --out DIR --stamp YYMMDD

Protocol: five_cities-261225.md. ``--root`` holds city_inputs.json, watering_days.csv, the Bandung unit
costs and the city price files. ``--work`` holds candidates, population, OSM extracts and the frozen °C
model of cooling_transfer.py. Readings: main, other, days120 (own prices, 120 watering days), bandung
(Bandung prices) and mix (own prices, tree species of Bandung).
``--reproduce FOLDER`` compares a Bandung run with the tables of an earlier folder.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tree_carbon_scenarios import shares_carbon  # noqa: E402

TYPES = ("street_trees", "depave_parking", "green_roof")


def unit_costs(a, city, reading):
    """Ten-year cost per tree or m2: item prices and watering of the city, spread of Bandung."""
    q = pd.read_csv(os.path.join(a.root, "bandung_unit_costs.csv"))
    if city == "bandung" or reading == "bandung":
        return q.assign(price_source="Bandung")
    days = pd.read_csv(os.path.join(a.root, "watering_days.csv")).set_index("city").ratio_to_bandung[city]
    if reading == "days120":
        days = 1.0
    own = pd.read_csv(os.path.join(a.root, "prices", f"project_prices-{city}.csv")).dropna(subset=["item_id", "price_rp"])
    assert own.item_id.is_unique, city
    own = own.set_index("item_id").price_rp.astype(float).to_dict()
    with open(os.path.join(a.root, "city_inputs.json"), encoding="utf8") as f:
        change = json.load(f)[city]["price_changes"]["other" if reading == "other" else "main"]
    bandung = q.drop_duplicates("item_id").set_index("item_id").price_rp
    own |= {i: (bandung[i] if v == "bandung" else v) for i, v in change.items()}
    m = (q.case == "middle").to_numpy()
    new = q.astype({"price_rp": float, "cost_rp": float, "quantity_over_10_years": float})
    new.loc[new.item_id.str.startswith("water"), "quantity_over_10_years"] *= days
    new.loc[m, "price_rp"] = [own.get(i, bandung[i]) for i in q.item_id[m]]
    new.loc[m, "cost_rp"] = (new.quantity_over_10_years * new.price_rp)[m]
    new["price_source"] = np.where(new.item_id.isin(own), "city", "Bandung")
    for t in TYPES:  # low and high keep the ratio to the middle cost that Bandung has
        k = (q.project_type == t).to_numpy()
        ratio = new.cost_rp[k & m].sum() / q.cost_rp[k & m].sum()
        new.loc[k & ~m, ["price_rp", "cost_rp"]] = q.loc[k & ~m, ["price_rp", "cost_rp"]].to_numpy() * ratio
        new.loc[k & ~m, "price_source"] = "Bandung low or high x ratio of the middle cost"
        assert new.cost_rp[k & (q.case == "low")].sum() <= new.cost_rp[k & m].sum() <= new.cost_rp[k & (q.case == "high")].sum()
    return new


def config_for(a, city, reading, costs):
    with open(os.path.join(HERE, "configs", "bandung_plan.json"), encoding="utf8") as f:
        c = json.load(f)
    if city == "bandung":
        return c
    with open(os.path.join(a.root, "city_inputs.json"), encoding="utf8") as f:
        here = json.load(f)[city]
    c = copy.deepcopy(c) | {"city": city}
    for t in TYPES:
        for k in ("low", "middle", "high"):
            c["unit_cost_rp"][t][k] = float(costs[(costs.project_type == t) & (costs.case == k)].cost_rp.sum())
        c["unit_cost_rp"][t]["source"] = f"price reading: {reading}"
    if reading != "mix":  # "mix" keeps the equal shares of Bandung
        c["unit_carbon_t"]["street_trees"] |= dict(zip(("low", "middle", "high"), map(float, shares_carbon(here["species_shares"]))))
        c["unit_carbon_t"]["street_trees"]["source"] = f"species model, shares {here['species_shares']}"
    if here.get("local_event"):
        c["local_event"] = here["local_event"]
    return c


def rows_of(out, city, reading, stamp):
    """One table with the same rows in every city."""
    R = []

    def add(scenario, measure, value, unit, low=None, high=None, status="simulated"):
        R.append({"city": city, "price_reading": reading, "scenario": scenario, "measure": measure, "value": value, "low": low, "high": high, "unit": unit, "status": status})

    read = lambda n: pd.read_csv(os.path.join(out, n))
    with open(os.path.join(out, "settings.json"), encoding="utf8") as f:
        c = json.load(f)
    with open(os.path.join(out, f"end_to_end_plan-{stamp}_summary.json"), encoding="utf8") as f:
        s = json.load(f)
    p = read("plans.csv").set_index("plan")
    best = p.loc["benefit per rupiah (CASTOR)"]
    for t, u in zip(TYPES, ("tree", "m2", "m2")):
        v = c["unit_cost_rp"][t]
        add("inputs", f"cost of {t} over ten years", v["middle"], f"Rp per {u}", v["low"], v["high"], "calculated from prices, assumed quantities")
    v = c["unit_carbon_t"]["street_trees"]
    add("inputs", "added carbon per planted tree, year 10", 1000 * v["middle"], "kg C per tree", 1000 * v["low"], 1000 * v["high"], "modelled, assumed species shares")
    n, area = s["quantity"]["street_trees"], s["quantity"]["depave_parking"] + s["quantity"]["green_roof"]
    add("plan Rp 50 billion", "trees", n, "trees")
    add("plan Rp 50 billion", "paving and roof area", area, "m2")
    add("plan Rp 50 billion", "sites", s["sites"], "sites")
    add("plan Rp 50 billion", "districts served", 100 * s["districts_served"] / best.districts, "%")
    add("plan Rp 50 billion", "added carbon, year 10", s["carbon_t"], "t C", *s["carbon_low_high"])
    add("plan Rp 50 billion", "price draws over the budget", 100 * s["share_of_draws_over_budget"], "%")
    b = read("smaller_budgets.csv").set_index("budget_rp")
    if s["carbon_t"] > 0:
        x = b.loc[50e9]
        add("plan Rp 50 billion", "cost of added carbon", x.rp_per_t_carbon / 1e6, "million Rp per t C", x.rp_per_t_low / 1e6, x.rp_per_t_high / 1e6)
    add("plan Rp 50 billion", "residents near a planted site, distance weighted", float(np.average(read("end_to_end_plan/plan.csv").residents_near, weights=read("end_to_end_plan/plan.csv").cooling_index_m2)), "residents")
    blind = p.loc["plan without residents"]
    add("plan without residents", "cooling times residents against the plan", 100 * (blind.resident_cooling / best.resident_cooling - 1), "%")
    add("plan without residents", "added carbon against the plan", 100 * (blind.carbon_t / best.carbon_t - 1) if best.carbon_t else np.nan, "%")
    if "hottest areas first" in p.index:
        add("hottest areas first", "score against the plan", 100 * (p.loc["hottest areas first"].score / best.score - 1), "%")
    for budget, x in b.iterrows():
        if budget < 50e9:
            add(f"plan Rp {budget / 1e9:g} billion", "trees", x.trees, "trees")
            add(f"plan Rp {budget / 1e9:g} billion", "added carbon, year 10", x.carbon_t, "t C", x.carbon_low, x.carbon_high)
            add(f"plan Rp {budget / 1e9:g} billion", "districts served", 100 * x.districts_served / best.districts, "%")
    x = read("budget_reserve.csv").set_index("share_within_budget")
    for k in (0.5, 0.8, 0.9):
        add(f"reserve for {k:.0%} certainty", "budget held back", 100 * x.reserve_share[k], "%")
        add(f"reserve for {k:.0%} certainty", "trees", x.trees[k], "trees")
    y = read("yearly_funding.csv").query("case == 'middle'").set_index("year").total_rp
    for k, name in ((1, "year 1"), (2, "year 2"), (3, "each later year")):
        add("yearly funding", name, y[k] / 1e9, "billion Rp")
    x = read("district_share.csv").query("budget_rp == 5e9").set_index("share_set_aside")
    add("30% set aside for all districts, Rp 5 billion", "benefit", 100 * x.benefit_change[0.3], "%")
    add("30% set aside for all districts, Rp 5 billion", "districts served", 100 * x.districts_served[0.3] / best.districts, "%")
    x = read("conditions.csv")
    for name, g in x.groupby("condition", sort=False):
        if name == "no change":
            continue
        g = g.set_index("plan")
        short = "loss of the district with the largest spending" if name.startswith("fire: all sites") else "local event" if name.startswith("local event") else name.split(":")[0]
        if name.startswith("effect"):
            add("cooling values of the °C model", "money for other types than trees", 100 * (1 - _tree_money(g, c)), "%")
            continue
        for how in ("old list continued", "planned again"):
            add(short, f"score, {how}", 100 * g.score_vs_no_change[how], "%")
        add(short, "trees, planned again", g.trees["planned again"], "trees")
    x = read("new_type.csv")
    for t, g in x.groupby("type", sort=False):
        f = g[g.share_of_budget > 0].cooling_factor
        add(f"new type: {t}", "smallest tested cooling factor that enters the plan", f.min() if len(f) else np.nan, "times the assumed cooling")
    path = os.path.join(out, "uncertain_prices.csv")
    if os.path.exists(path):
        x = read("uncertain_prices.csv").set_index("method").vs_reserve_plan
        add("uncertain prices", "staged plan (20% first) against a fixed plan with reserve", 100 * x["4 staged, first 20%"], "%")
        add("uncertain prices", "ranked list against a fixed plan with reserve", 100 * x["ranked list until the money is spent"], "%")
    path = os.path.join(out, f"degraded_conditions-{stamp}_cases.csv")
    if os.path.exists(path):
        x = pd.read_csv(path).set_index("case")
        for k in (10, 30, 50):
            add(f"{k}% of sites refused", "loss with reserve list, largest draw", 100 * x.list_loss_worst[f"{k}% of sites refused"], "%")
            add(f"{k}% of sites refused", "loss without reserve list, mean", 100 * x.no_reserve_loss_mean[f"{k}% of sites refused"], "%", None, 100 * x.no_reserve_loss_worst[f"{k}% of sites refused"])
        add("19 cases", "cases with a loss of at most 2.5%, reserve list", int((x.list_loss_worst.round(3) <= 0.025).sum()), "cases of 19")
        add("19 cases", "largest loss, reserve list", 100 * x.list_loss_worst.max(), "%")
    path = os.path.join(out, f"temperature-{stamp}.json")
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            t = json.load(f)
        d = read(f"temperature-{stamp}_districts.csv")
        d = d[(d.project_type == "street_trees") & (d.year == 10)]
        w, z = d[d.district == "whole city"].iloc[0], d[d.district != "whole city"].sort_values("change_c").iloc[0]
        label = "simulated" if city == "bandung" else "simulated, transfer from Bandung; the transfer FAILED its tests, do not use as a result"
        label += "" if t["may_be_used"] else "; FAILS the range rule, do not use"
        name = "Rp 50 billion of trees, air temperature after ten years"
        add(name, "mean change over the city", w.change_c, "°C", w.largest_change_c, w.smallest_change_c, label)
        add(name, "mean change at homes", t["homes_mean_c"], "°C", None, None, label)
        add(name, "district with the largest change", z.change_c, "°C", z.largest_change_c, z.smallest_change_c, f"{z.district}; {label}")
        add(name, "residents with at least 0.01 °C", 100 * t["residents_with_0_01_c"], "%", None, None, label)
        add(name, "change of the city mean when inputs stay in the Bandung range", 100 * t["change_when_limited"], "%", None, None, "check")
        add(name, "cells with new trees outside the Bandung range", 100 * t["cells_with_trees_outside_range"], "%", None, None, "check")
        add(name, "city cells outside the Bandung range of elevation", 100 * t["city_cells_outside_elevation"], "%", None, None, "check")
    d = pd.DataFrame(R)
    d.to_csv(os.path.join(out, f"summary-{stamp}.csv"), index=False, float_format="%.6g")
    return d


def _tree_money(g, c):
    """Share of the money for trees in the plan with the °C values."""
    x = g.loc["planned again"]
    return 1.0 if x.other_m2 == 0 else max(0.0, x.trees * c["unit_cost_rp"]["street_trees"]["middle"] / (x.spent_bn * 1e9))


def join(root, stamp):
    """One row per measure with the five cities side by side, their mean, and the lowest and highest city."""
    import glob

    cities = ["bandung", "jakarta", "medan", "banjarmasin", "makassar"]
    names = {"main": "own prices", "other": "own prices, other reading", "days120": "own prices, 120 watering days", "bandung": "Bandung prices", "mix": "own prices, Bandung tree species"}
    files = [f for c in cities for f in glob.glob(os.path.join(root, c, "*", f"summary-{stamp}.csv"))]
    d = pd.concat([pd.read_csv(f) for f in files if os.path.basename(os.path.dirname(f)) in names], ignore_index=True)
    b = d[d.city == "bandung"]  # Bandung has one price list, so it stands beside the others in each reading
    d = pd.concat([d, *(b.assign(price_reading=k) for k in names if k != "main")], ignore_index=True)
    key = ["price_reading", "scenario", "measure", "unit"]
    assert not d.duplicated([*key, "city"]).any()
    d["order"] = d.groupby(["price_reading", "city"]).cumcount()  # some rows are missing in some cities
    order = d.groupby(key).order.mean() + 1e3 * pd.Series({k: i for i, k in enumerate(names)}).reindex(d.groupby(key).order.mean().index.get_level_values(0)).to_numpy()
    w = d.pivot(index=key, columns="city", values="value").reindex(columns=cities)
    t = w.assign(mean=w.mean(axis=1), lowest=w.min(axis=1), lowest_city=w.apply(lambda x: x.idxmin() if x.notna().any() else "", axis=1), highest=w.max(axis=1), highest_city=w.apply(lambda x: x.idxmax() if x.notna().any() else "", axis=1), cities=w.notna().sum(axis=1))
    t.loc[t.lowest == t.highest, ["lowest_city", "highest_city"]] = "no difference"
    # The °C transfer failed its tests, so a mean over the cities would hide that.
    t.loc[t.index.get_level_values("unit").isin(["°C"]) | t.index.get_level_values("scenario").str.contains("air temperature"), "mean"] = np.nan
    t["status"] = d[d.city != "bandung"].groupby(key).status.first().reindex(t.index)
    t = t.assign(order=order).sort_values("order").drop(columns="order").reset_index()
    t["price_reading"] = t.price_reading.map(names)
    t.to_csv(os.path.join(root, f"five_cities-{stamp}.csv"), index=False, float_format="%.5g")
    d.drop(columns="order").to_csv(os.path.join(root, f"five_cities-{stamp}_with_ranges.csv"), index=False, float_format="%.5g")
    return t


def compare(out, old):
    """Every number of an earlier folder must come back; new rows and columns are allowed."""
    names = ["plans.csv", "budget_reserve.csv", "yearly_funding.csv", "smaller_budgets.csv", "district_share.csv", "conditions.csv", "new_type.csv", "uncertain_prices.csv", "end_to_end_plan/plan.csv", "end_to_end_plan-261225_districts.csv", "end_to_end_plan-261225_assumptions.csv", "degraded_conditions-261225_cases.csv"]
    bad = 0
    for n in names:
        if not os.path.exists(os.path.join(out, n)):
            print("not run:", n)
            bad += 1
            continue
        x, y = pd.read_csv(os.path.join(out, n)), pd.read_csv(os.path.join(old, n))
        key = {"plans.csv": "plan"}.get(n)
        if key:
            x = x.set_index(key).loc[y[key]].reset_index()
        same = len(x) == len(y) and all(np.allclose(x[k], y[k], rtol=1e-5, atol=1e-9, equal_nan=True) if y[k].dtype.kind in "fiu" else (x[k].fillna("") == y[k].fillna("")).all() for k in y)
        print("same" if same else "DIFFERENT", n)
        bad += not same
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--city", required=True)
    p.add_argument("--reading", default="main", choices=["main", "other", "days120", "bandung", "mix"])
    for n in ("root", "work", "out"):
        p.add_argument("--" + n, required=True)
    p.add_argument("--stamp", required=True)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--no-temperature", action="store_true")
    p.add_argument("--short", action="store_true", help="skip uncertain prices and the 19 cases")
    p.add_argument("--reproduce")
    p.add_argument("--only-summary", action="store_true", help="write the summary again from finished tables")
    p.add_argument("--join", action="store_true", help="join the summaries below --out")
    a = p.parse_args()
    if a.join:
        t = join(a.out, a.stamp)
        print(t[t.price_reading == "own prices"].drop(columns=["price_reading", "status", "cities"]).round(3).to_string())
        return
    if a.only_summary:
        rows_of(a.out, a.city, a.reading, a.stamp)
        return
    os.makedirs(a.out, exist_ok=True)
    costs = unit_costs(a, a.city, a.reading)
    c = config_for(a, a.city, a.reading, costs)
    path, table = os.path.join(a.out, "settings.json"), os.path.join(a.out, "unit_costs.csv")
    cand = os.path.join(a.work, "candidates", f"{a.city}.csv.gz")
    pop = os.path.join(a.work, "population", f"{a.city}.tif")
    costs.to_csv(table, index=False)
    env = os.environ | {"CASTOR_CONFIG": path, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def run(job):
        name, args = job
        t = time.time()
        with open(os.path.join(a.out, "logs", name + ".log"), "w") as f:
            code = subprocess.run([sys.executable, os.path.join(HERE, args[0]), *args[1:]], env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        print(f"{name}: {'done' if code == 0 else 'FAILED'} in {time.time() - t:.0f} s", flush=True)
        return code

    def write(config):
        with open(path, "w", encoding="utf8") as f:
            json.dump(config, f, indent=1, ensure_ascii=False)

    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    o, st = a.out, a.stamp
    write(c)
    if not a.reproduce:
        c["cooling_c"] = None
        write(c)
        if a.reading == "main" and not a.no_temperature:
            code = run(("temperature", ["cooling_transfer.py", "city", "--city", a.city, "--work", a.work, "--first-work", os.path.join(a.work, "borders"), "--config", path, "--candidates", cand, "--population", pop, "--osm", os.path.join(a.work, "osm", "{city}_green_candidates.osm.pbf"), "--out", o, "--stamp", st, "--jobs", str(a.jobs)]))
            if code:
                sys.exit(code)
        done = os.path.join(o, f"temperature-{st}.json")
        if a.reading == "main" and os.path.exists(done):
            with open(done, encoding="utf8") as f:
                ok = json.load(f)["may_be_used"]
            d = pd.read_csv(os.path.join(o, f"temperature-{st}_districts.csv"))
            d = d[(d.district == "whole city") & (d.year == 10)].set_index("project_type").degree_hectares_per_1000_units
            c["cooling_c"] = {t: -float(v) for t, v in d.items()} if ok else None
            write(c)
    jobs = [
        ("plan", ["castor_plan.py", "--config", path, "--candidates", cand, "--budget", "50e9", "--out-analyses", o, "--out-inference", os.path.join(o, "end_to_end_plan"), "--stamp", st]),
        ("costs", ["plan_costs.py", HERE, cand, table, o]),
        ("compare", ["plan_compare.py", HERE, cand, o]),
        ("conditions", ["changing_conditions.py", HERE, cand, table, o]),
    ]
    if not a.short:
        jobs += [
            ("refused", ["degraded_conditions.py", "run", "--config", path, "--candidates", cand, "--out-analyses", o, "--stamp", st]),
            ("prices", ["uncertain_prices.py", HERE, cand, o, "300"]),
        ]
    with ThreadPoolExecutor(a.jobs) as pool:
        codes = list(pool.map(run, jobs[::-1]))
    if any(codes):
        sys.exit("a step failed, see logs/")
    print(rows_of(o, a.city, a.reading, st)[["scenario", "measure", "value", "low", "high", "unit"]].to_string())
    if a.reproduce:
        sys.exit(compare(o, a.reproduce))


if __name__ == "__main__":
    main()
