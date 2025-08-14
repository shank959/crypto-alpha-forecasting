import unittest

import numpy as np
import pandas as pd

import utils


class TestWeightedSpearman(unittest.TestCase):
    def test_perfect(self) -> None:
        y = np.array([5, 4, 3, 2, 1], dtype=float)
        p = np.array([50, 40, 30, 20, 10], dtype=float)
        rho = float(utils.weighted_spearmanr(y, p))
        self.assertAlmostEqual(rho, 1.0, places=6)

    def test_reversed(self) -> None:
        y = np.array([1, 2, 3, 4, 5], dtype=float)
        p = np.array([50, 40, 30, 20, 10], dtype=float)
        rho = float(utils.weighted_spearmanr(y, p))
        self.assertAlmostEqual(rho, -1.0, places=6)

    def test_ties(self) -> None:
        y = np.array([1, 1, 2, 2, 3], dtype=float)
        p = np.array([10, 9, 8, 7, 6], dtype=float)
        rho = float(utils.weighted_spearmanr(y, p))
        self.assertTrue(np.isfinite(rho))
        self.assertGreater(rho, 0.0)

    def test_group_global(self) -> None:
        # Build a tiny panel with two timestamps
        df = pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    [
                        "2021-01-01 00:00",
                        "2021-01-01 00:00",
                        "2021-01-01 00:15",
                        "2021-01-01 00:15",
                    ],
                    utc=True,
                ),
                "y": [0.2, -0.1, 0.05, -0.02],
                "p": [0.3, -0.2, 0.01, -0.05],
            }
        )
        # Global score on concatenated vectors should be finite
        rho = float(utils.weighted_spearmanr(df["y"].to_numpy(), df["p"].to_numpy()))
        self.assertTrue(np.isfinite(rho))


if __name__ == "__main__":
    unittest.main()
