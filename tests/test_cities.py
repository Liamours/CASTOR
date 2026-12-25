"""Price and carbon settings of a city, and the join of the summaries."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import run_city  # noqa: E402
from tree_carbon_scenarios import SPECIES, shares_carbon  # noqa: E402

ITEMS = [("plant", 1), ("water_tree", 240), ("feed_tree", 20)]


def root(tmp_path):
    rows = [(t, c, i, n, 100, 100 * n * f) for t in run_city.TYPES for c, f in (("low", 0.5), ("middle", 1), ("high", 3)) for i, n in ITEMS]
    pd.DataFrame(rows, columns=["project_type", "case", "item_id", "quantity_over_10_years", "price_rp", "cost_rp"]).to_csv(tmp_path / "bandung_unit_costs.csv", index=False)
    pd.DataFrame({"city": ["bandung", "x"], "ratio_to_bandung": [1.0, 0.25]}).to_csv(tmp_path / "watering_days.csv", index=False)
    (tmp_path / "prices").mkdir()
    pd.DataFrame({"item_id": ["plant"], "price_rp": [5000]}).to_csv(tmp_path / "prices" / "project_prices-x.csv", index=False)
    (tmp_path / "city_inputs.json").write_text(json.dumps({"x": {"price_changes": {"main": {}, "other": {"plant": 1000}}}}))
    return argparse.Namespace(root=str(tmp_path))


def test_city_cost_uses_own_prices_and_watering(tmp_path):
    a = root(tmp_path)

    def cost(reading, case="middle"):
        d = run_city.unit_costs(a, "x", reading)
        return d[(d.project_type == "street_trees") & (d.case == case)].cost_rp.sum()

    assert cost("main") == 5000 + 60 * 100 + 20 * 100
    assert cost("other") == 1000 + 60 * 100 + 20 * 100
    assert cost("days120") == 5000 + 240 * 100 + 20 * 100
    assert cost("bandung") == 261 * 100
    assert np.isclose(cost("main", "high") / cost("main"), 3)  # the spread of Bandung


def test_equal_shares_give_the_bandung_carbon():
    assert np.allclose(shares_carbon({k: 0.2 for k in SPECIES}), [0.0189, 0.0741, 0.2228], atol=1e-4)
    one = [shares_carbon({k: 1.0})[1] for k in ("Mimusops elengi", "Pterocarpus indicus")]
    assert np.allclose(one, [0.024, 0.163], atol=2e-3)  # Task 8 report


def test_join_shows_each_city_and_no_mean_for_failed_celsius(tmp_path):
    for city, v in (("bandung", 1.0), ("medan", 3.0)):
        (tmp_path / city / "main").mkdir(parents=True)
        pd.DataFrame({"city": city, "price_reading": "main", "scenario": "s", "measure": ["a", "b"], "value": v, "low": None, "high": None, "unit": ["%", "°C"], "status": ""}).to_csv(tmp_path / city / "main" / "summary-1.csv", index=False)
    t = run_city.join(str(tmp_path), "1")
    t = t[t.price_reading == "own prices"].set_index("measure")
    assert t["mean"]["a"] == 2 and t.highest_city["a"] == "medan" and np.isnan(t["mean"]["b"])
