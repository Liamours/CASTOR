"""Task 12 (ground_truth_benchmarks): one table per part of CASTOR and a summary.

Reads the newest score table of each experiment up to ``--stamp`` and rebuilds
every benchmark table, so no number is typed by hand.

    python experiments/benchmarks.py --analyses DIR --stamp YYMMDD
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform

import numpy as np
import pandas as pd

TASK = "ground_truth_benchmarks"
SEED = 20261223
SUMMARY = [
    "part",
    "reference_data",
    "held_out",
    "metric",
    "simple_baseline",
    "simple_score",
    "published_method",
    "published_score",
    "castor_score",
    "improvement_over_best_other",
    "low_95",
    "high_95",
    "pass_bar",
    "met",
]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--analyses", required=True)
    p.add_argument("--stamp", required=True)
    a = p.parse_args()

    sources = {}

    def read(name):
        head, tail = name.split("*")
        found = sorted(glob.glob(os.path.join(a.analyses, name)))
        # Stamps look like 261223 or 261223v3; the six digits are the date.
        found = [f for f in found if os.path.basename(f)[len(head) :][:6] <= a.stamp]
        path = max(found, key=lambda f: os.path.basename(f)[len(head) : -len(tail)])
        name = os.path.basename(path)
        with open(path, "rb") as f:
            sources[name] = hashlib.sha256(f.read()).hexdigest()
        return pd.read_csv(path)

    out, tables = [], {}

    def add(*values):
        out.append(dict(zip(SUMMARY, values, strict=True)))

    # Task 1
    s = read("air_temperature_check-*_scores.csv")
    d = read("air_temperature_check-*_differences.csv")
    tables["air_temperature"] = s
    label = {
        "af": "afternoon",
        "af_buffered": "afternoon, 500 m gap",
        "am": "morning",
        "pm": "evening",
    }
    for test, name in label.items():
        v = s[s.test == test].set_index("method")
        forests = d[(d.test == test) & d.against.isin(["shandas_rf", "shandas_rf_xy"])]
        c = forests.loc[forests.rmse_reduction.idxmin()]
        better = c.rmse_reduction >= 0.1 and c.rmse_reduction_low > 0
        add(
            f"Air temperature, {name}",
            "Heat Watch Bandung, 31 July 2022",
            "1 km blocks",
            "RMSE (C)",
            "surface temperature alone",
            v.rmse["surface_temp"],
            "multi-scale random forest, Shandas et al. 2019"
            + (", with coordinates" if c.against.endswith("_xy") else ""),
            v.rmse[c.against],
            v.rmse["ours"],
            c.rmse_reduction,
            c.rmse_reduction_low,
            c.rmse_reduction_high,
            "10% lower RMSE and higher Spearman",
            bool(better and c.spearman_gain_low > 0),
        )

    # Task 2
    s = read("surface_temperature_gaps-*_scores.csv")
    d = read("surface_temperature_gaps-*_differences.csv")
    tables["surface_temperature"] = s
    tests = {
        "cloud": ("copied cloud shapes", "median_shift", "DINEOF"),
        "area": ("2 km blocks", "interpolation", "random forest with residuals"),
        "shape": ("copied Banjarmasin gap", "interpolation", "same random forest"),
        "city": ("a whole city", "training_mean", "same random forest, no residuals"),
    }
    for test, (held, simple, published) in tests.items():
        v = s[(s.test == test) & (s.city == "all")].set_index("method")
        if v.empty:
            continue
        c = d[(d.test == test) & (d.city == "all")].iloc[0]
        cover = v.coverage_90["ours"]
        add(
            f"Surface temperature, {test}",
            "Landsat, five cities",
            held,
            "MAE (C)",
            simple,
            v.mae[simple],
            published,
            v.mae["published"],
            v.mae["ours"],
            c.mae_reduction,
            c.low,
            c.high,
            f"10% lower MAE; 90% interval covers 85-95% (here {cover:.0%})",
            bool(c.mae_reduction >= 0.1 and c.low > 0 and 0.85 <= cover <= 0.95),
        )

    # Task 3
    s = read("shade_simulation-*_substitute_tiles.csv")
    tables["shade"] = s
    t = s.groupby("tile")[["tmrt_mae_c", "shade_mae_h", "constant_mae_c"]].mean()
    q = read("shade_simulation-*_timing.csv")
    tables["shade_timing"] = q
    best = q[(q.threads == 1) & (q.hours == "07-17")].groupby("method").total_s.median()
    faster = best["SOLWEIG"] / best["substitute"]
    rng = np.random.default_rng(SEED)
    i = rng.integers(0, len(t), (2000, len(t)))
    cut = 1 - t.tmrt_mae_c.to_numpy()[i].sum(1) / t.constant_mae_c.to_numpy()[i].sum(1)
    add(
        "Mean radiant temperature",
        "SOLWEIG (a model; no field measurement exists)",
        "1 km tiles, same three days",
        "MAE (C)",
        "one value per tile and day",
        t.constant_mae_c.mean(),
        "none run; SOLWEIG is the reference itself",
        np.nan,
        t.tmrt_mae_c.mean(),
        1 - t.tmrt_mae_c.sum() / t.constant_mae_c.sum(),
        *np.quantile(cut, [0.025, 0.975]),
        f"MAE below 2 C; shade below 0.5 h (here {t.shade_mae_h.mean():.4f} h); "
        f"10 times faster than SOLWEIG over the same hours (here {faster:.1f})",
        bool(t.tmrt_mae_c.mean() < 2 and t.shade_mae_h.mean() < 0.5 and faster >= 10),
    )
    s = read("shade_simulation-*_new_days.csv")
    tables["shade_days"] = s
    add(
        "Mean radiant temperature, new day",
        "SOLWEIG (a model; no field measurement exists)",
        "24 clear days; year and tiles left out together",
        "MAE (C), worst day",
        "",
        np.nan,
        "",
        np.nan,
        s.tmrt_mae_c.max(),
        np.nan,
        np.nan,
        np.nan,
        "MAE below 2 C",
        bool(s.tmrt_mae_c.max() < 2),
    )

    # Task 4
    s = read("air_cooling_scenarios-*_scores.csv")
    tables["air_cooling"] = s
    v = s.set_index("method")
    for model, end, part in (
        ("ours", "", "Cooling model with position"),
        ("ours_no_position", "_no_position", "Cooling model used for project effects"),
    ):
        c = v.loc["invest"]
        add(
            part,
            "Heat Watch Bandung, 31 July 2022",
            "1 km blocks",
            "RMSE (C)",
            "mean of the training blocks",
            v.rmse["constant"],
            "InVEST Urban Cooling",
            v.rmse["invest"],
            v.rmse[model],
            c[f"{model}_rmse_reduction"],
            c[f"reduction_low{end}"],
            c[f"reduction_high{end}"],
            "lower RMSE and higher Spearman than InVEST",
            bool(c[f"reduction_low{end}"] > 0 and c[f"gain_low{end}"] > 0),
        )

    # Tasks 7 and 8
    s = read("tree_carbon_scenarios-*_growth_check.csv")
    tables["tree_growth"] = s
    v = s.set_index("growth_model").error_cm.abs()
    add(
        "Tree growth",
        "one species in Surabaya, 37 years",
        "never used for fitting",
        "error of trunk width (cm)",
        "simple calculation, middle",
        v["simple, middle"],
        "Singapore species equation, site factor 1.0",
        v["species, site factor 1.0"],
        v["species, site factor 0.75"],
        np.nan,
        np.nan,
        np.nan,
        "none set; one site cannot test a model",
        None,
    )

    # Task 11
    s = read("budget_allocation-*_methods.csv")
    h = read("budget_allocation-*_hypervolume.csv")
    tables["allocation"] = s
    tables["allocation_hypervolume"] = h
    for case, name in (("middle", "middle values"), ("conflict", "goals conflict")):
        m = s[s.case == case].pivot_table(
            index="budget_bn_rp", columns="method", values="score"
        )
        g = h[h.case == case]
        ours = g[g.method == "CASTOR, budget splits"].set_index("budget_bn_rp")["mean"]
        rest = {
            m_: g[g.method == m_].set_index("budget_bn_rp")["mean"]
            for m_ in ("greedy", "NSGA-II", "NSGA-II, greedy start")
        }
        strong = rest["NSGA-II, greedy start"]
        gap = s[(s.case == case) & (s.method == "CASTOR")].gap_to_exact_pct.max()
        add(
            f"Allocation, {name}",
            "exact integer solver",
            f"same sites and costs, {len(m)} budgets",
            "mean hypervolume",
            "greedy",
            rest["greedy"].mean(),
            "NSGA-II started from the greedy plan",
            strong.mean(),
            ours.mean(),
            ours.mean() / max(strong.mean(), rest["greedy"].mean()) - 1,
            np.nan,
            np.nan,
            "at least greedy at each budget; within 1% of exact "
            f"(largest gap {gap:.3f}%); larger hypervolume than NSGA-II from "
            "random plans",
            bool(
                (m["CASTOR"] >= m["greedy"] - 1e-9).all()
                and gap < 1
                and (ours > rest["NSGA-II"]).all()
            ),
        )

    # Task 10
    s = read("degraded_conditions-*_cases.csv")
    tables["degraded_conditions"] = s
    ours = s.allocator_loss_worst.max()
    other = min(s.list_loss_worst.max(), s.original_loss_worst.max())
    add(
        "Missing data and wrong assumptions",
        "best plan made with full knowledge",
        f"{len(s)} cases, same rules for refused sites and money left",
        "largest loss",
        "original plan",
        s.original_loss_worst.max(),
        f"none found for this setting; ranked list {s.list_loss_worst.max():.4f}",
        np.nan,
        ours,
        1 - ours / other,
        np.nan,
        np.nan,
        "smaller largest loss than the ranked list and the original plan",
        bool(ours < other - 1e-3),
    )

    stem = os.path.join(a.analyses, f"{TASK}-{a.stamp}")
    d = pd.DataFrame(out)
    d.round(4).to_csv(stem + "_summary.csv", index=False)
    for name, t in tables.items():
        t.to_csv(f"{stem}_{name}.csv", index=False)
    settings = {
        "task": TASK,
        "note": "Rebuilds tables from finished score files. It trains no model.",
        "seed": SEED,
        "shade_interval": "95%, 2,000 draws of tiles",
        "score_files_sha256": sources,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    with open(stem + "_settings.json", "w", encoding="utf8") as f:
        json.dump(settings, f, indent=2)
    show = ["part", "metric", "simple_score", "published_score", "castor_score"]
    print(d[[*show, "improvement_over_best_other", "met"]].round(3).to_string())


if __name__ == "__main__":
    main()
