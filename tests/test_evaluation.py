"""Invariants for held-out spatial and temporal evaluation."""

import unittest

import numpy as np

from castor_model.benchmarks.baseline import evaluate_retrospective
from castor_model.evaluation.leakage import DataLeakageError
from castor_model.evaluation.splits import (
    make_expanding_year_split,
    make_spatial_group_kfold,
)
from castor_model.geospatial.raster import tile_block_ids


class EvaluationTests(unittest.TestCase):
    def test_tile_margins_do_not_wrap_into_adjacent_rows(self):
        rows = np.array([0, 23])
        cols = np.array([2, 15])
        blocks = tile_block_ids((25, 30), rows, cols)
        self.assertTrue((blocks[:, :2] == -1).all())
        self.assertTrue((blocks[:, 25:] == -1).all())
        self.assertTrue((blocks[24] == -1).all())
        np.testing.assert_array_equal(blocks[rows, cols], [4, 1])
        with self.assertRaises(ValueError):
            tile_block_ids((25, 30), rows, -cols)

    def test_noninteger_indices_are_rejected_on_both_axes(self):
        valid = np.arange(3)
        for invalid in (
            valid + 0.5,
            valid.astype(bool),
            valid.astype("timedelta64[ns]"),
        ):
            for r, c in ((invalid, valid), (valid, invalid)):
                with self.assertRaises(ValueError):
                    tile_block_ids((3, 3), r, c)

    def test_full_tile_grid_matches_projected_blocks(self):
        from castor_model.evaluation.splits import assign_spatial_block_ids

        rows, cols = np.indices((26, 37))
        r, c = rows.ravel(), cols.ravel()
        blocks = tile_block_ids(rows.shape, r, c)
        expected = assign_spatial_block_ids(c * 90, (r.max() - r) * 90)
        np.testing.assert_array_equal(blocks.ravel(), expected)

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
