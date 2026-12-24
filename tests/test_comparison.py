"""The comparison methods of Task 2 must get the rows and features of our model."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

try:
    import pandas as pd
    import surface_temperature_model as task2
except ImportError as e:  # rasterio and geopandas are not in the short install
    raise unittest.SkipTest(str(e)) from e


class ComparisonTests(unittest.TestCase):
    def test_same_rows_and_features(self):
        rng = np.random.default_rng(0)
        n, names = 500, ["a", "b", "c", "d"]
        X = pd.DataFrame(rng.normal(size=(n, 4)), columns=names)
        c = SimpleNamespace(
            name="x", X=X, median=X.a.to_numpy() * 2, xy=rng.uniform(0, 5000, (n, 2))
        )
        others = X.iloc[:50] + 1, np.zeros(50)
        known, target = np.arange(400), np.arange(400, n)
        folds = [(known[known % 4 != k], known[known % 4 == k]) for k in range(4)]
        seen = []

        def fit(X, y, rng, **_):
            seen.append(X)
            return SimpleNamespace(predict=lambda Z: np.zeros(len(Z)))

        with (
            mock.patch.object(task2, "gbm", fit),
            mock.patch.object(task2, "forest", fit),
        ):
            task2.baselines(c, others, folds, known, target)
        for X in seen:
            self.assertEqual(list(X.columns), names)
        final = [len(X) for X in seen if len(X) == len(known) + 50]
        self.assertEqual(len(final), 2)  # one final fit for each method
        used = np.unique(np.concatenate([X.index for X in seen if len(X) != 50]))
        self.assertFalse(set(target) & set(used))


if __name__ == "__main__":
    unittest.main()
