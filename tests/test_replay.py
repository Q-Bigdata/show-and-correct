"""Regression tests for the replay definitions. Run from the package root."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import show_and_correct as sc


class TestReplay(unittest.TestCase):
    def test_percentile(self):
        x = np.array([3., 1., 1., 4., 4., 8.])
        expected = np.array([3., 1.5, 1.5, 4.5, 4.5, 6.]) / 6
        np.testing.assert_array_equal(sc.accuracy_percentile(x), expected)
        np.testing.assert_allclose(sc.accuracy_percentile([10.]), [1.])
        np.testing.assert_allclose(sc.accuracy_percentile(np.ones(3)), [2 / 3] * 3)

    def test_midpoint(self):
        pool = sc.Donor(np.arange(26), np.arange(26))
        q = np.array([-1., 12.5, 12.5001, 30.])
        u = np.array([0., 0., 0., 0.999])
        np.testing.assert_array_equal(pool.draw(q, u), [0, 0, 1, 25])

    def test_permutation_and_band(self):
        class Constant:
            def __init__(self, r):
                self.r = r

            def draw(self, x, u):
                return np.full_like(x, self.r)

        # The first value is the anchor. The two cutoffs include equality.
        s = np.array([1., 2., 3., 4., 5., 6.])
        orders = np.array([[0, 1, 2, 3, 4, 5], [0, 5, 3, 2, 4, 1]])
        donors = {"support": (-100, 100), "acc": [Constant(c) for c in [0., .5, 1.]]}
        r = sc.simulate(s, 0., 1., "first1", 2, orders, np.zeros_like(orders, dtype=float),
                        donors, dgp="acc", extra={"disp_seed": 1})
        np.testing.assert_allclose(r["Y"], np.array([1., 1., 2., 2.5, 5., 6.])[orders])

    def test_donor_order_and_identity(self):
        # The same gap occurs many times. Every response has its own record key.
        j = np.arange(180)
        d = pd.DataFrame({"network": np.where(j < 90, "Centralized", "Decentralized"),
                          "group_number": 1, "task": "q", "subject_id": j,
                          "s": 2. + j % 90, "d1": 1., "y2": 1. + (j % 90 + 1.) * (j + 1.) / 200.,
                          "truth": 1., "GT": j // 90, "lx": np.log(2. + j % 90),
                          "x": np.asarray(j % 90, float), "r": j / 200.})
        a = sc.make_donors(d, .5)
        b = sc.make_donors(d.sample(frac=1., random_state=20261226), .5)
        for k in ("ratio", "additive", "ratio_cen", "ratio_dec", "acc"):
            aa, bb = (a[k], b[k]) if k == "acc" else ([a[k]], [b[k]])
            for first, second in zip(aa, bb):
                np.testing.assert_array_equal(first.k, second.k)
                np.testing.assert_array_equal(first.v, second.v)
        with self.assertRaises(ValueError):
            sc.make_donors(pd.concat([d, d.iloc[[0]]]), .5)


if __name__ == "__main__":
    unittest.main()
