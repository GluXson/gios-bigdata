import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from scripts import ocena_chronologiczna as chrono


def hourly(start, hours, lag=1.0):
    times = [start + timedelta(hours=h) for h in range(hours)]
    return pl.DataFrame({
        "kod_stacji": ["A"] * hours,
        "data_czas_utc": times,
        "pm25": [10.0] * hours,
        "pm25_lag24": [lag] * hours,
    })


class FoldsTests(unittest.TestCase):
    def test_training_uses_only_labels_known_at_issue_time(self):
        start = datetime(2025, 1, 1)
        frame = hourly(start - timedelta(hours=200), 400)
        origins = [start, start + timedelta(hours=100)]
        end = start + timedelta(hours=200)
        for origin, train, test in chrono.folds(frame, frame, origins, end):
            self.assertLess(train["data_czas_utc"].max(), origin - timedelta(hours=24))
            self.assertEqual(train.height, frame.filter(pl.col("data_czas_utc") < origin - timedelta(hours=24)).height)
            self.assertGreaterEqual(test["data_czas_utc"].min(), origin)
            self.assertEqual(test.height, 100)

    def test_test_rows_require_persistence(self):
        start = datetime(2025, 1, 1)
        frame = hourly(start, 48).with_columns(
            pl.when(pl.int_range(pl.len()) % 2 == 0).then(None).otherwise(pl.col("pm25_lag24")).alias("pm25_lag24")
        )
        (_, _, test), = chrono.folds(frame, frame, [start], start + timedelta(hours=48))
        self.assertEqual(test.height, 24)
        self.assertEqual(test["pm25_lag24"].null_count(), 0)


class Era5Tests(unittest.TestCase):
    def test_missing_file_names_download_command(self):
        with self.assertRaisesRegex(FileNotFoundError, "download_openmeteo era5"):
            chrono.with_era5(hourly(datetime(2025, 1, 1), 2), Path("brak.parquet"))

    def test_unmatched_keys_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "era5.parquet"
            pl.DataFrame({
                "kod_stacji": ["B"], "data_czas_utc": [datetime(2025, 1, 1)],
                **{name: [1.0] for name in chrono.ERA5},
            }).write_parquet(path)
            with self.assertRaisesRegex(ValueError, "Brak dopasowanych"):
                chrono.with_era5(hourly(datetime(2025, 1, 1), 2), path)


if __name__ == "__main__":
    unittest.main()
