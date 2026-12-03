import math
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from scripts import delta_features as delta
from scripts import gold_features as gold
from scripts import model_pm25 as modeling
from scripts import silver_features
from scripts import simulator

START = datetime(2024, 1, 1)
HOURS = 400
STATIONS = [f"S{i}" for i in range(8)]
TINY = {
    "learning_rate": 0.2, "trees_per_cycle": 5, "max_cycles": 3, "patience": 2, "refine_rounds": 0,
    "val_share": 0.25, "val_block_hours": 48, "embargo_hours": 24, "calibrate": False,
}
PARAMS = {"min_samples_leaf": 5, "max_leaf_nodes": 15}


def make_silver(path):
    rng = np.random.default_rng(0)
    parts = []
    for i, station in enumerate(STATIONS):
        t = np.arange(HOURS)
        pm = 15 + 8 * np.sin(t / 30 + i) + rng.exponential(3, HOURS)
        pm[rng.random(HOURS) < 0.05] = np.nan
        parts.append(pl.DataFrame({
            "kod_stacji": station,
            "data_czas_utc": [START + timedelta(hours=int(h)) for h in t],
            "pm25": pm,
            "temperature_2m": 2 + 5 * np.sin(t / 12) + rng.normal(0, 1, HOURS),
            "relative_humidity_2m": rng.uniform(50, 100, HOURS),
            "precipitation": rng.exponential(0.1, HOURS),
            "surface_pressure": rng.normal(1000, 5, HOURS),
            "wind_speed_10m": np.abs(rng.normal(10, 5, HOURS)),
            "wind_direction_10m": rng.uniform(0, 360, HOURS),
            "wysokosc_m": 100.0 + 10 * i,
            "siatka_szerokosc": 50.0 + 0.1 * i * (1 if i % 2 else -1),
            "siatka_dlugosc": 19.0 + 0.07 * i,
            "typ_stacji": gold.STATION_TYPES[i % 3],
            "typ_obszaru": gold.AREA_TYPES[i % 3],
        }).with_columns(pl.col("pm25").fill_nan(None)))
    base = pl.concat(parts).sort("kod_stacji", "data_czas_utc")
    silver_features.add_features(base).write_parquet(path)


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.tmp.name) / "silver.parquet"
        make_silver(cls.source)
        columns = list(dict.fromkeys([*gold.KEY_COLUMNS, delta.TARGET, *gold.FEATURE_COLUMNS]))
        base = pl.read_parquet(cls.source).select(columns).sort(gold.KEY_COLUMNS)
        cls.full = delta.add_features(base).with_columns(
            pl.col("typ_stacji").cast(gold.STATION_TYPE_ENUM),
            pl.col("typ_obszaru").cast(gold.AREA_TYPE_ENUM),
        )
        cls.train = cls.full.filter(pl.col(delta.RATIO).is_not_null())
        cls.features = ["pm25_d1", "pm25_lag24", "sasiedzi_pm25_d1", "wind_speed_10m", "godziny_ciszy_24h",
                        "temperature_2m", "wiatr_u", "stacja_kat", "typ_stacji"]
        cls.ratio = modeling.train_ratio_model(cls.train, cls.features, weight_power=1.0, params=PARAMS, stages=TINY)
        cls.level = modeling.train_level_model(cls.train, cls.features, params=PARAMS, stages=TINY)
        cls.when = START + timedelta(hours=300)

    @classmethod
    def tearDownClass(cls):
        simulator._stations.cache_clear()
        cls.tmp.cleanup()

    def full_row(self, station, when):
        return self.full.filter((pl.col(delta.STATION) == station) & (pl.col(delta.TIME) == when))

    def test_window_gives_same_features_as_full_grid(self):
        for station in ("S0", "S5"):
            row = simulator.scenario_features(station, self.when, source=self.source)
            expected = self.full_row(station, self.when)
            for name in [*delta.FEATURES_ALL, delta.BASE_3D, delta.TARGET]:
                got, want = row[name][0], expected[name][0]
                if isinstance(want, float) or isinstance(got, float):
                    if want is None or got is None:
                        self.assertEqual(got, want, name)
                    else:
                        self.assertTrue(math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-9), name)
                else:
                    self.assertEqual(got, want, name)
            self.assertEqual(row.schema[delta.STATION_CODE], self.full.schema[delta.STATION_CODE])

    def test_prediction_matches_model_on_full_grid(self):
        table = simulator.simulate("S3", self.when, {"zmiana": self.ratio, "poziom": self.level}, source=self.source)
        expected = self.full_row("S3", self.when)
        self.assertAlmostEqual(table["prognoza"][0], round(float(modeling.predict_level(self.ratio, expected, self.features)[0]), 1))
        self.assertAlmostEqual(table["prognoza"][1], round(float(modeling.predict_direct(self.level, expected, self.features)[0]), 1))
        self.assertEqual(table["rzeczywiste"][0], round(expected[delta.TARGET][0], 1))
        self.assertEqual(table["scenariusz"][0], "pogoda z reanalizy")

    def test_weather_scenario_is_consistent(self):
        base_row = simulator.scenario_features("S2", self.when, source=self.source)
        row = simulator.scenario_features("S2", self.when, {"wind_speed_10m": 2.0, "wind_direction_10m": 90.0},
                                          source=self.source)
        self.assertEqual(row["wind_speed_10m"][0], 2.0)
        self.assertEqual(row["godziny_ciszy_24h"][0], 24)
        self.assertAlmostEqual(row["wiatr_sr_12h"][0], 2.0)
        self.assertAlmostEqual(row["wiatr_u"][0], -2.0)
        self.assertEqual(row["pm25_d1"][0], base_row["pm25_d1"][0])
        self.assertEqual(row["sasiedzi_pm25_d1"][0], base_row["sasiedzi_pm25_d1"][0])

    def test_scenario_hides_actual_value(self):
        table = simulator.simulate("S1", self.when, {"zmiana": self.ratio}, overrides={"temperature_2m": -10},
                                   source=self.source)
        self.assertIsNone(table["rzeczywiste"][0])
        self.assertIn("temperature_2m=-10", table["scenariusz"][0])

    def test_alarm_follows_threshold(self):
        table = simulator.simulate("S1", self.when, {"zmiana": self.ratio}, threshold=0.0, source=self.source)
        self.assertTrue(table["alarm"][0])
        table = simulator.simulate("S1", self.when, {"zmiana": self.ratio}, threshold=1e9, source=self.source)
        self.assertFalse(table["alarm"][0])

    def test_accepts_iso_text(self):
        table = simulator.simulate("S1", self.when.isoformat(sep=" "), {"zmiana": self.ratio}, source=self.source)
        self.assertEqual(table["godzina_utc"][0], self.when)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            simulator.scenario_features("BRAK", self.when, source=self.source)
        with self.assertRaises(ValueError):
            simulator.scenario_features("S1", self.when, {"pm25": 5.0}, source=self.source)
        with self.assertRaises(ValueError):
            simulator.scenario_features("S1", START + timedelta(hours=HOURS + 10), source=self.source)
        with self.assertRaises(ValueError):
            simulator.simulate("S1", self.when, {"bez_rodzaju": object()}, source=self.source)


class TuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "silver.parquet"
            make_silver(source)
            columns = list(dict.fromkeys([*gold.KEY_COLUMNS, delta.TARGET, *gold.FEATURE_COLUMNS]))
            base = pl.read_parquet(source).select(columns).sort(gold.KEY_COLUMNS)
        cls.frame = delta.add_features(base).filter(pl.col(delta.RATIO).is_not_null())
        cls.features = ["pm25_d1", "pm25_lag24", "temperature_2m", "wind_speed_10m"]

    def test_table_is_sorted_and_marks_current_params(self):
        grid = [{"max_leaf_nodes": 7, "min_samples_leaf": 5}, {}, {"max_leaf_nodes": 15, "min_samples_leaf": 20}]
        table = modeling.tune_params(self.frame, self.features, grid=grid, stages=TINY)
        self.assertEqual(table.height, 3)
        self.assertEqual(table["RMSE_val"].to_list(), sorted(table["RMSE_val"].to_list()))
        current = table.filter((pl.col("max_leaf_nodes") == modeling.PARAMS["max_leaf_nodes"])
                               & (pl.col("min_samples_leaf") == modeling.PARAMS["min_samples_leaf"]))
        self.assertEqual(current["zmiana_vs_obecne_proc"][0], 0.0)
        best = modeling.best_params(table)
        self.assertEqual(set(best), set(modeling.TUNED))

    def test_level_kind_and_unknown_params(self):
        table = modeling.tune_params(self.frame, self.features, grid=[{"max_leaf_nodes": 7}], kind="level", stages=TINY)
        self.assertEqual(table.height, 1)
        with self.assertRaises(ValueError):
            modeling.tune_params(self.frame, self.features, grid=[{"learning_rate": 0.5}], stages=TINY)
        with self.assertRaises(ValueError):
            modeling.tune_params(self.frame, self.features, grid=[{}], kind="inny", stages=TINY)

    def test_default_grid_covers_current_params(self):
        current = {name: modeling.PARAMS[name] for name in ("max_leaf_nodes", "min_samples_leaf")}
        self.assertIn(current, modeling.PARAM_GRID)
        self.assertEqual(len(modeling.PARAM_GRID), 5)


if __name__ == "__main__":
    unittest.main()
