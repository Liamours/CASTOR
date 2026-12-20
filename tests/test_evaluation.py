"""Invariants for held-out spatial and temporal evaluation."""

import unittest

import numpy as np

from castor_model.benchmarks.baseline import evaluate_retrospective
from castor_model.evaluation.leakage import DataLeakageError
from castor_model.evaluation.splits import (
    make_expanding_year_split,
    make_spatial_group_kfold,
)


class EvaluationTests(unittest.TestCase):
    def test_groups_stay_together(self):
        groups = np.repeat(np.arange(10), np.arange(1, 11))
        visits = np.zeros_like(groups)
        for train, held_out in make_spatial_group_kfold(groups):
            self.assertTrue(set(groups[train]).isdisjoint(groups[held_out]))
            visits[held_out] += 1
        np.testing.assert_array_equal(visits, np.ones_like(groups))

    def test_refit_precedes_test(self):
        years = np.repeat(np.arange(5), 2)
        split = make_expanding_year_split(years)
        self.assertLess(years[split.refit_idx].max(), years[split.test_idx].min())

    def test_concurrent_baseline_is_rejected(self):
        with self.assertRaises(DataLeakageError):
            evaluate_retrospective({}, np.empty(0), hist_max_year=1, eval_year=1)
