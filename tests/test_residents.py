import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import castor_plan as plan  # noqa: E402
from residents import near  # noqa: E402


def test_a_home_nearby_counts_more():
    one = np.array([1.0])
    got = near(np.array([0.0, 100.0]), np.zeros(2), [0, 0], np.zeros(1), np.zeros(1), one)
    assert np.isclose(got[0], 1) and 0 < got[1] < got[0]


def test_large_and_small_sites_share_one_scale():
    g = np.arange(-1500, 1501, 50.0)
    x, y = (v.ravel() for v in np.meshgrid(g, g))
    got = near(np.zeros(2), np.zeros(2), [10, 400], x, y, np.ones(len(x)))
    assert np.isclose(*got, rtol=0.02)


def test_plan_follows_residents_only_with_the_column():
    o = pd.DataFrame({"site": [0, 1], "cap": [5, 5], "cooling": [1.0, 1.0], "carbon": [1.0, 1.0], "residents": [1.0, 1.0]})
    a, b = plan.unit_value(o, 0.5)
    assert a == b
    o["residents"] = [1.0, 9.0]
    a, b = plan.unit_value(o, 0.5)
    assert b > a
