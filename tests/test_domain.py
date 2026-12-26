"""Regression tests for the blind search and rounded boundary guards."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curing.decisions import strict
from curing.search import LOW, HIGH, group_inputs
from curing.benchmarks import coverage


class Limits(unittest.TestCase):
    def test_float_rounding(self):
        inputs = group_inputs(np.stack([LOW, HIGH])).reshape(-1, 4)
        result = strict(inputs)
        self.assertTrue(np.all((result[:, 2:] >= LOW) & (result[:, 2:] <= HIGH)))
        np.testing.assert_array_equal(inputs[:, :2], result[:, :2])
        np.testing.assert_array_equal(result, strict(result))

    def test_range_guard(self):
        for values in (LOW - .001, HIGH + .001):
            with self.assertRaises(AssertionError):
                strict(group_inputs(values).reshape(-1, 4))

    def test_intersection(self):
        best = np.array([[1., .95], [.95, .94], [.1, .99], [.1, .2]])
        np.testing.assert_array_equal(coverage(best, [1, 2, 3], .95), [2, 2, 1])


if __name__ == "__main__":
    unittest.main()
