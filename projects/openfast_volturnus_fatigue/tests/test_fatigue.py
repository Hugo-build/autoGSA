import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import cycles, equivalent_range, model_checks


class FatigueTests(unittest.TestCase):
    def test_reference_and_plateau(self):
        self.assertTrue(model_checks()[0]["passed"])

    def test_residue(self):
        self.assertEqual(list(cycles([0,1,2,3])), [(3,0.5)])
        self.assertEqual(list(cycles([2,2,2])), [])

    def test_signed_ranges_and_frequency(self):
        self.assertEqual(equivalent_range([-3,3,-3], 1, 4, 1), 6)
        self.assertAlmostEqual(equivalent_range([0,6,0], 1, 4, 2), 6/2**0.25)

    def test_invalid_history(self):
        with self.assertRaises(ValueError):
            list(cycles([0,float("nan"),1]))
