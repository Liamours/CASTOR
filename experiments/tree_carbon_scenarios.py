"""Task 8 (tree_carbon_scenarios): carbon added by newly planted street trees.

Two models are run for a cohort of planted trees:

* ``simple``: the calculation from the table in issue #2 (constant diameter
  growth, two mortality rates).
* ``species``: diameter growth by species from the Singapore municipal tree
  inventory (Zeide form, dD/dt = a * D**b * exp(-c * (D - 1))), with a Monte Carlo
  over growth parameters, a site factor, mortality, planting size and biomass.

Added carbon is the carbon gained since planting by the trees still alive, in
tonnes of C. Carbon present at planting and carbon of dead trees do not count.

    python experiments/tree_carbon_scenarios.py settings --out DIR --stamp YYMMDD
    python experiments/tree_carbon_scenarios.py run      --out DIR --stamp YYMMDD
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm

SEED = 20261223
N_TREES = 100
YEARS = (5, 10)
CARBON_FRACTION = 0.47
D_PLANT = 5.0
SIMPLE = {
    # case: growth cm/yr, mortality years 1-5, mortality after year 5
    "low": (1.0, 0.093, 0.038),
    "middle": (2.0, 0.070, 0.038),
    "high": (2.6, 0.040, 0.015),
}
# Posterior median and 89% interval of a, b, c: Table S1 of the Singapore study
# (https://ecoevorxiv.org/repository/view/7237/).
SPECIES = {
    "Pterocarpus indicus": ((3.20, 2.07, 4.49), (0.26, 0.14, 0.44), (0.03, 0.02, 0.04)),
    "Swietenia macrophylla": (
        (1.15, 0.84, 1.60),
        (0.60, 0.46, 0.74),
        (0.05, 0.05, 0.06),
    ),
    "Samanea saman": ((0.79, 0.61, 1.04), (0.92, 0.80, 1.04), (0.06, 0.05, 0.06)),
    "Mimusops elengi": ((2.21, 1.93, 2.52), (0.09, 0.05, 0.15), (0.06, 0.05, 0.07)),
    "Filicium decipiens": ((2.33, 1.54, 3.29), (0.37, 0.18, 0.65), (0.10, 0.08, 0.13)),
}
# Triangular (low, mode, high) for the inputs that are not species parameters.
INPUTS = {
    "site_factor": (0.4, 0.75, 1.0),
    "mortality_1_5": (0.040, 0.070, 0.121),
    "mortality_6_10": (0.015, 0.038, 0.047),
    "planting_diameter_cm": (3.0, 5.0, 8.0),
    "biomass_factor": (0.7, 1.0, 1.3),
    "carbon_fraction": (0.44, 0.47, 0.49),
}
N_DRAWS = 20000


def tree_carbon_kg(d_cm, fraction=CARBON_FRACTION):
    """Aboveground carbon of one tree in kg (Ngo and Lum 2018 street trees)."""
    return fraction * np.exp(-2.413 + 2.511 * np.log(d_cm))


def survivors(m1, m2, year):
    """Share of planted trees alive after ``year`` years."""
    return (1 - m1) ** min(year, 5) * (1 - m2) ** max(year - 5, 0)


def simple_added_carbon(growth, m1, m2, year, n=N_TREES, d0=D_PLANT):
    """Tonnes of C gained by survivors with constant diameter growth."""
    gain = tree_carbon_kg(d0 + growth * year) - tree_carbon_kg(d0)
    return n * survivors(m1, m2, year) * gain / 1000


def grow(d0, a, b, c, years, factor=1.0, step=0.1):
    """Integrate the Zeide growth equation; returns the diameter after ``years``."""
    d = np.array(d0, float, copy=True)
    for _ in range(int(round(years / step))):
        k1 = factor * a * d**b * np.exp(-c * (d - 1))
        mid = d + 0.5 * step * k1
        d = d + step * factor * a * mid**b * np.exp(-c * (mid - 1))
    return d


def lognormal_ppf(u, stats):
    """Quantile of a lognormal matching a median and an 89% interval."""
    med, lo, hi = stats
    sigma = (np.log(hi) - np.log(lo)) / (2 * norm.ppf(0.945))
    return med * np.exp(sigma * norm.ppf(u))


def triangular_ppf(u, tri):
    lo, mode, hi = tri
    f = (mode - lo) / (hi - lo)
    return np.where(
        u < f,
        lo + np.sqrt(u * (hi - lo) * (mode - lo)),
        hi - np.sqrt((1 - u) * (hi - lo) * (hi - mode)),
    )


NAMES = ["species", "growth_parameters", *INPUTS]


def species_model(u, year, species=None, shares=None):
    """Added tonnes of C per 100 trees. ``u`` has one uniform column per input.

    ``shares`` maps species to their share of the planted trees; the default is an equal mix.

    ``growth_parameters`` moves a, b and c of a species together through its a
    value; b moves the other way, because the study reports a trade-off.
    """
    v = {n: triangular_ppf(u[:, 2 + i], t) for i, (n, t) in enumerate(INPUTS.items())}
    keys = list(SPECIES)
    if shares:
        assert set(shares) <= set(keys) and abs(sum(shares.values()) - 1) < 1e-6
        edges = np.cumsum([shares.get(k, 0.0) for k in keys])
        pick = np.minimum(np.searchsorted(edges, u[:, 0], side="right"), len(keys) - 1)
    elif species is None:
        pick = np.minimum((u[:, 0] * len(keys)).astype(int), len(keys) - 1)
    else:
        pick = np.full(len(u), keys.index(species))
    a, b, c = (np.empty(len(u)) for _ in range(3))
    for i, k in enumerate(keys):
        m = pick == i
        a[m] = lognormal_ppf(u[m, 1], SPECIES[k][0])
        b[m] = lognormal_ppf(1 - u[m, 1], SPECIES[k][1])
        c[m] = SPECIES[k][2][0]
    d0 = v["planting_diameter_cm"]
    d = grow(d0, a, b, c, year, v["site_factor"])
    alive = (1 - v["mortality_1_5"]) ** min(year, 5)
    alive = alive * (1 - v["mortality_6_10"]) ** max(year - 5, 0)
    frac = v["carbon_fraction"]
    gain = (tree_carbon_kg(d, frac) - tree_carbon_kg(d0, frac)) * v["biomass_factor"]
    return N_TREES * alive * gain / 1000


def variance_shares(year, rng, n=N_DRAWS):
    """First-order and total Sobol indices (Saltelli and Jansen estimators)."""
    A, B = rng.random((n, len(NAMES))), rng.random((n, len(NAMES)))
    fa, fb = species_model(A, year), species_model(B, year)
    var = np.var(np.concatenate([fa, fb]))
    rows = []
    for i, name in enumerate(NAMES):
        ab = A.copy()
        ab[:, i] = B[:, i]
        f = species_model(ab, year)
        rows.append(
            {
                "model": "species",
                "year": year,
                "input": name,
                "first_order": np.mean(fb * (f - fa)) / var,
                "total": 0.5 * np.mean((fa - f) ** 2) / var,
            }
        )
    return pd.DataFrame(rows)


def shares_carbon(shares, year=10):
    """Low, middle and high tonnes of C per tree for a mix; the draws of ``run`` for that year."""
    rng = np.random.default_rng(SEED)
    for y in YEARS:
        u = rng.random((N_DRAWS, len(NAMES)))
        if y == year:
            return np.percentile(species_model(u, y, shares=shares), [5, 50, 95]) / N_TREES


def one_at_a_time(year):
    """Range of the simple model when one input moves from its low to high case."""
    lo, mid, hi = (SIMPLE[k] for k in ("low", "middle", "high"))
    rows = []
    for i, name in enumerate(["growth", "mortality_1_5", "mortality_6_10"]):
        ends = []
        for case in (lo, hi):
            x = list(mid)
            x[i] = case[i]
            ends.append(simple_added_carbon(*x, year))
        rows.append(
            {"model": "simple", "year": year, "input": name, "range_tC": np.ptp(ends)}
        )
    d = pd.DataFrame(rows)
    d["share_of_summed_ranges"] = d.range_tC / d.range_tC.sum()
    return d


def growth_check():
    """Compare both growth models with field diameters not used by either model."""
    a, b, c = (p[0] for p in SPECIES["Pterocarpus indicus"])
    observed = 49.83  # Surabaya campus, planted 1988, 37 years
    rows = [
        ("simple, low", D_PLANT + 1.0 * 37),
        ("simple, middle", D_PLANT + 2.0 * 37),
        ("simple, high", D_PLANT + 2.6 * 37),
    ]
    for f in INPUTS["site_factor"]:
        rows.append((f"species, site factor {f}", float(grow(5.0, a, b, c, 37, f))))
    d = pd.DataFrame(rows, columns=["growth_model", "predicted_dbh_cm"])
    d.insert(0, "site", "Surabaya, Pterocarpus indicus, 37 years")
    d["observed_mean_dbh_cm"] = observed
    d["error_cm"] = d.predicted_dbh_cm - observed
    return d


def settings():
    return {
        "task": "tree_carbon_scenarios",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "recorded_before_results": True,
        "seed": SEED,
        "draws": N_DRAWS,
        "trees": N_TREES,
        "years": YEARS,
        "simple_cases": SIMPLE,
        "species_parameters_median_and_89pct": SPECIES,
        "species_mix": "equal shares (assumption)",
        "triangular_inputs_low_mode_high": INPUTS,
        "input_sources": {
            "site_factor": "ASSUMPTION: Bandung growth relative to Singapore; "
            "cooler, less irrigated and compacted sites. Not measured.",
            "mortality_1_5": "low and mode Hilbert et al. 2019 Table 2; high is "
            "20.25% loss in 21 months in Sao Paulo (Rotermund et al. 2012), "
            "as a yearly rate",
            "mortality_6_10": "Hilbert et al. 2019 Table 2, post-establishment",
            "planting_diameter_cm": "ASSUMPTION",
            "biomass_factor": "ASSUMPTION: error of the biomass equation",
            "carbon_fraction": "IPCC 0.47; range is an assumption",
        },
        "range_reported": "5th to 95th percentile of the draws",
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
    }


def run(out, stamp):
    base = os.path.join(out, f"tree_carbon_scenarios-{stamp}")
    if not os.path.exists(base + "_settings.json"):
        raise SystemExit("write the settings first")
    rng = np.random.default_rng(SEED)
    rows = []
    for year in YEARS:
        s = {k: simple_added_carbon(*v, year) for k, v in SIMPLE.items()}
        rows.append(("simple", "all", year, s["low"], s["middle"], s["high"]))
        u = rng.random((N_DRAWS, len(NAMES)))
        for sp in [None, *SPECIES]:
            q = np.percentile(species_model(u, year, sp), [5, 50, 95])
            rows.append(("species", sp or "equal mix", year, *q))
    cols = ["model", "species", "year", "low_tC", "middle_tC", "high_tC"]
    pd.DataFrame(rows, columns=cols).round(3).to_csv(base + "_cases.csv", index=False)
    pd.concat([one_at_a_time(y) for y in YEARS]).round(3).to_csv(
        base + "_ranking_simple.csv", index=False
    )
    pd.concat([variance_shares(y, rng) for y in YEARS]).round(3).to_csv(
        base + "_ranking_species.csv", index=False
    )
    growth_check().round(2).to_csv(base + "_growth_check.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["settings", "run"])
    p.add_argument("--out", required=True)
    p.add_argument("--stamp", required=True)
    a = p.parse_args()
    if a.stage == "settings":
        path = os.path.join(a.out, f"tree_carbon_scenarios-{a.stamp}_settings.json")
        with open(path, "w", encoding="utf8") as f:
            json.dump(settings(), f, indent=2)
    else:
        run(a.out, a.stamp)


if __name__ == "__main__":
    main()
