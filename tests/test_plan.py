"""Checks on the allocation of Task 9 and the replacement rules of Task 10."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from castor_plan import allocate, check, spend  # noqa: E402
from degraded_conditions import Build, ranked, replan  # noqa: E402


def world(n=60, seed=0):
    rng = np.random.default_rng(seed)
    o = pd.DataFrame({"site": np.arange(n), "type": "street_trees"})
    o["cap"] = rng.integers(1, 6, n)
    o["unit"], o["fixed"] = 3.0, 2.0
    o["cooling"], o["carbon"] = 1.0, 1.0
    o["cost"] = o.fixed + o.unit * o.cap
    return o, np.ones(n)


class PlanTests(unittest.TestCase):
    def test_equal_sites_are_taken_in_table_order(self):
        o, value = world()
        q, bound = allocate(o, value, 200)
        check(o, q, 200)
        self.assertLessEqual(q @ value, bound + 1e-9)
        for _, same in o.assign(q=q).groupby("cap"):
            self.assertTrue((np.diff(same.q) <= 0).all())

    def test_refused_sites_are_replaced_within_budget(self):
        o, value = world()
        blocked = set(range(0, 60, 2))
        r = ranked(o, value)
        keys = list(zip(r.site, r.type))
        down_the_list = Build(o, value, blocked, 200).carry_out(keys, r.cap)
        for b in (replan(o, value, Build(o, value, blocked, 200)), down_the_list):
            self.assertFalse({k[0] for k in b.built} & blocked)
            self.assertGreaterEqual(b.left, 0)
            self.assertLess(b.left, b.cheapest)

    def test_spend_counts_the_site_cost_once(self):
        o, _ = world(3)
        self.assertEqual(spend(o, np.array([1, 0, 2])), 2 * 2 + 3 * 3)


if __name__ == "__main__":
    unittest.main()
