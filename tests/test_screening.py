"""Properties of paired rankings and date resampling."""

import unittest

import numpy as np

from castor_model.evaluation.metrics import score
from castor_model.screening.ranking import overlaps, ranks
from castor_model.screening.uncertainty import fractional, resample


class ScreeningTests(unittest.TestCase):
    def test_ties_preserve_shortlist_size(self):
        for size in range(2, 12):
            _, low, high, positions = ranks(np.zeros((1, size)))
            mass = fractional(low, high)
            np.testing.assert_allclose(mass.sum(axis=0), np.arange(1, size + 1))
            np.testing.assert_array_equal(positions[0], np.arange(1, size + 1))

    def test_reversed_order_reaches_minimum_overlap(self):
        ids = np.arange(12)
        values = ids.astype(float)
        for row in overlaps(ids, values, -values):
            k = row["k"]
            self.assertEqual(row["shared"], max(0, 2 * k - len(ids)))
            self.assertEqual(row["shared"], score(ids, values, -values, k)["shared"])

    def test_incomplete_draw_is_excluded_for_all_methods(self):
        cube = np.ones((2, 3, 2))
        cube[0, 0, 0] = np.nan
        draws = np.arange(len(cube))[:, None]
        samples, complete, lost = resample(cube, draws)
        self.assertEqual(samples.shape, (1, 2, 3))
        np.testing.assert_array_equal(complete, ~lost.any(axis=1))
