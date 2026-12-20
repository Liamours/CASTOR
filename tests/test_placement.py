"""Checks on missing evidence, selection and exposure bounds."""

import unittest
from itertools import product

from castor_model.placement.exposure import (
    FACTS,
    FAIL,
    PASS,
    UNKNOWN,
    exposure,
    outcome,
)
from castor_model.placement.replay import changes, paired


class PlacementTests(unittest.TestCase):
    def test_all_fact_combinations(self):
        for values in product((PASS, FAIL, UNKNOWN), repeat=len(FACTS)):
            expected = (
                FAIL if FAIL in values else UNKNOWN if UNKNOWN in values else PASS
            )
            self.assertEqual(outcome(dict(zip(FACTS, values))), expected)

    def test_unobserved_exposure_has_no_estimate(self):
        for key in ("lower", "upper", "demand_rate"):
            self.assertIsNone(exposure([])[key])

    def test_effect_depends_on_remaining_capacity(self):
        priority = range(2)
        state = {i: dict.fromkeys(FACTS, PASS) for i in priority}
        state[1][FACTS[0]] = UNKNOWN
        check = dict(id=1, facts=FACTS[:1])
        for cap in (1, 2):
            self.assertEqual(len(changes(check, priority, state, cap)), cap)

    def test_shared_unknowns_cancel(self):
        for n in range(6):
            result = dict(confirmed=0, unknown=range(n))
            self.assertEqual(
                paired(result, result), dict(difference=0, lower=0, upper=0)
            )
