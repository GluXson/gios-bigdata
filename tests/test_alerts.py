import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from scripts import alerts
from scripts import delta_features as delta

START = datetime(2024, 1, 1)


class BlockedFoldsTests(unittest.TestCase):
    def setUp(self):
        hours = [START + timedelta(hours=i) for i in range(24 * 150)]
        self.frame = pl.DataFrame({delta.TIME: hours * 2})
        self.splits = alerts.blocked_folds(self.frame, folds=3, block_hours=48, embargo_hours=24, seed=1)

    def test_every_row_is_held_exactly_once(self):
        held = np.sum([held for _, held in self.splits], axis=0)
        self.assertTrue((held == 1).all())

    def test_fit_rows_respect_embargo_after_held_blocks(self):
        hours = delta.epoch_hours(self.frame)
        for fit_mask, held_mask in self.splits:
            self.assertFalse((fit_mask & held_mask).any())
            held_hours = np.unique(hours[held_mask])
            for gap in range(1, 25):
                self.assertFalse(np.isin(hours[fit_mask] - gap, held_hours).any())

    def test_every_held_fold_covers_both_quarters(self):
        for _, held_mask in self.splits:
            quarters = self.frame.filter(pl.Series(held_mask))[delta.TIME].dt.quarter().unique().to_list()
            self.assertEqual(sorted(quarters), [1, 2])


class ThresholdTests(unittest.TestCase):
    def test_threshold_table_reaches_targets_and_ignores_nan(self):
        rng = np.random.default_rng(3)
        truth = np.abs(rng.normal(30, 20, 8000))
        score = truth + rng.normal(0, 6, 8000)
        score[:50] = np.nan
        rows = alerts.threshold_table(truth, score, level=35.0, recalls=(0.7, 0.9))
        self.assertAlmostEqual(rows[0]["recall_proc"], 70.0, delta=1.5)
        self.assertAlmostEqual(rows[1]["recall_proc"], 90.0, delta=1.5)
        self.assertGreater(rows[0]["prog_dokladny"], rows[1]["prog_dokladny"])

    def test_precision_recall_curve_is_monotone_in_recall(self):
        rng = np.random.default_rng(4)
        truth = np.abs(rng.normal(30, 20, 3000))
        score = truth + rng.normal(0, 6, 3000)
        curve = alerts.precision_recall_curve(truth, score, thresholds=np.array([20.0, 30.0, 40.0]))
        recalls = [row["recall_proc"] for row in curve]
        self.assertEqual(recalls, sorted(recalls, reverse=True))


if __name__ == "__main__":
    unittest.main()
