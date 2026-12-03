import math
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from scripts import delta_features as delta
from scripts import gold_features as gold
from scripts import horizon_models as hm
from scripts import model_pm25 as modeling
from scripts import silver_features

START = datetime(2024, 1, 1)
HOURS = 400
STATIONS = [f"S{i}" for i in range(8)]
TINY = {
    "learning_rate": 0.2, "trees_per_cycle": 5, "max_cycles": 3, "patience": 2, "refine_rounds": 0,
    "val_share": 0.25, "val_block_hours": 48, "embargo_hours": 24, "calibrate": False,
}
PARAMS = {"min_samples_leaf": 5, "max_leaf_nodes": 15}
COLUMNS = list(dict.fromkeys([*gold.KEY_COLUMNS, delta.TARGET, *gold.FEATURE_COLUMNS]))

# cecha horyzontu 24 h -> odpowiednik w zbiorze delta (Iteracja 2)
SAME_AS_DELTA = {
    "pm25_b1": "pm25_d1", "pm25_b2": "pm25_d2", "pm25_b3": "pm25_d3", "pm25_max_b1": "pm25_max_d1",
    "zmiana_b1_b2": "zmiana_d1_d2", "zmiana_b2_b3": "zmiana_d2_d3", "pm25_ost": "pm25_lag24",
    "ost_do_b1": "lag24_do_d1", "sasiedzi_pm25_b1": "sasiedzi_pm25_d1", "sasiedzi_do_b1": "sasiedzi_do_d1",
    "temp_vs_b1": "temp_vs_d1", "temp_vs_okno": "temp_vs_3d", "wiatr_vs_b1": "wiatr_vs_d1",
    "wiatr_vs_okno": "wiatr_vs_3d", "wilg_vs_b1": "wilg_vs_d1", "cisnienie_vs_b1": "cisnienie_vs_d1",
    **{name: name for name in [*delta.STAGNATION, *delta.SEASON, delta.STATION_CODE]},
}


def make_base():
    rng = np.random.default_rng(1)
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
    return silver_features.add_features(pl.concat(parts).sort("kod_stacji", "data_czas_utc"))


def close(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return a == b


class HorizonFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.silver = make_base()
        cls.base = cls.silver.select(COLUMNS).sort(gold.KEY_COLUMNS)

    def at(self, frame, station, when):
        return frame.filter((pl.col(delta.STATION) == station) & (pl.col(delta.TIME) == when)).row(0, named=True)

    def test_24h_features_equal_iteration2_features(self):
        mine = hm.add_features(self.base, 24)
        ref = delta.add_features(self.base)
        for station, hour in (("S0", 150), ("S3", 300), ("S7", 399)):
            when = START + timedelta(hours=hour)
            got, want = self.at(mine, station, when), self.at(ref, station, when)
            for name, ref_name in SAME_AS_DELTA.items():
                self.assertTrue(close(got[name], want[ref_name]), f"{name} vs {ref_name}: {got[name]} != {want[ref_name]}")

    def test_features_use_only_pm25_from_window(self):
        hour = 300
        when = START + timedelta(hours=hour)
        features = list(dict.fromkeys([*hm.MODEL1_FEATURES, *hm.MODEL2_FEATURES]))
        for h in hm.HORIZONS:
            oldest, newest = hm.window_hours(h)
            first, last = when - timedelta(hours=oldest), when - timedelta(hours=newest)
            outside = ~pl.col(delta.TIME).is_between(first, last)
            changed = self.base.with_columns(
                pl.when(outside).then(pl.col("pm25") * 3 + 50).otherwise(pl.col("pm25")).alias("pm25")
            )
            before, after = self.at(hm.add_features(self.base, h), "S2", when), self.at(hm.add_features(changed, h), "S2", when)
            for name in features:
                self.assertTrue(close(before[name], after[name]), f"h={h}: {name} zależy od PM2.5 spoza okna")
            inside = self.base.with_columns(
                pl.when(pl.col(delta.TIME) == last).then(pl.lit(500.0)).otherwise(pl.col("pm25")).alias("pm25")
            )
            self.assertEqual(self.at(hm.add_features(inside, h), "S2", when)["pm25_ost"], 500.0)

    def test_one_hour_blocks(self):
        frame = hm.add_features(self.base, 1)
        series = self.base.filter(pl.col(delta.STATION) == "S1")["pm25"]
        r = self.at(frame, "S1", START + timedelta(hours=200))
        for name, lag in (("pm25_b1", 1), ("pm25_b2", 2), ("pm25_b3", 3), ("pm25_ost", 1), ("pm25_max_b1", 1)):
            self.assertTrue(close(r[name], series[200 - lag]), name)

    def test_feature_lists(self):
        self.assertEqual(len(hm.MODEL1_FEATURES), len(gold.FEATURE_COLUMNS) - 1)
        self.assertEqual(len(hm.MODEL2_FEATURES), len(delta.FEATURES_ALL) - 2)
        for features in (hm.MODEL1_FEATURES, hm.MODEL2_FEATURES):
            self.assertFalse(set(features) & set(hm.SILVER_LAGS))
            self.assertFalse(set(features) & modeling.FORBIDDEN)
        self.assertIn(hm.BASE, hm.MODEL2_FEATURES)

    def test_window_hours(self):
        self.assertEqual(hm.window_hours(24), (95, 24))
        self.assertEqual(hm.window_hours(1), (3, 1))
        for bad in (0, -1, 1.5, True, 43):
            with self.assertRaises(ValueError):
                hm.window_hours(bad)


class HorizonModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.tmp.name) / "silver.parquet"
        make_base().write_parquet(cls.source)
        keys = pl.read_parquet(cls.source).select(gold.KEY_COLUMNS)
        hour = pl.col(delta.TIME) - pl.lit(START)
        cls.train_keys = keys.filter(hour < pl.duration(hours=230))
        cls.test_keys = keys.filter(hour >= pl.duration(hours=330))
        cls.h = 6
        cls.train, cls.test = hm.build_frames(cls.h, cls.train_keys, cls.test_keys, source=cls.source)
        cls.cache_dir = Path(cls.tmp.name) / "cache"
        cls.models, cls.loaded = hm.fit_models(cls.train, cls.h, params=PARAMS, stages=TINY, directory=cls.cache_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_frames_follow_keys_and_base(self):
        self.assertTrue(self.train[delta.TIME].max() < self.test[delta.TIME].min())
        self.assertEqual(self.train[delta.TARGET].null_count(), 0)
        self.assertTrue((self.test[hm.BASE] >= delta.MIN_BASE).all())
        self.assertNotIn("pm25_lag168", self.train.columns)

    def test_models_are_cached(self):
        self.assertEqual(self.loaded, {"Model 1": False, "Model 2": False})
        self.assertEqual(self.models["Model 1"].kind_, "level")
        self.assertEqual(self.models["Model 2"].kind_, "ratio")
        self.assertEqual(self.models["Model 2"].base_, hm.BASE)
        _, again = hm.fit_models(self.train, self.h, params=PARAMS, stages=TINY, directory=self.cache_dir)
        self.assertEqual(again, {"Model 1": True, "Model 2": True})
        _, other = hm.fit_models(self.train.head(self.train.height - 5), self.h, params=PARAMS, stages=TINY,
                                 directory=self.cache_dir)
        self.assertEqual(other, {"Model 1": False, "Model 2": False})

    def test_draw_and_table(self):
        rows, seed = hm.draw(self.test, 3, seed=7)
        self.assertEqual(seed, 7)
        self.assertEqual(rows[delta.STATION].n_unique(), 3)
        self.assertTrue(rows.equals(hm.draw(self.test, 3, seed=7)[0]))
        table = hm.forecast_table(self.models, rows, self.h)
        self.assertEqual(table.columns, ["stacja", "godzina_utc", "dane_od_utc", "dane_do_utc", "ostatni_pomiar",
                                         "model_1", "model_2", "rzeczywiste", "blad_model_1", "blad_model_2"])
        expected = modeling.predict_level(self.models["Model 2"], rows, hm.MODEL2_FEATURES)
        np.testing.assert_allclose(table["model_2"].to_numpy(), np.round(expected, 1))
        self.assertEqual(table["rzeczywiste"].to_list(), rows[delta.TARGET].round(1).to_list())
        self.assertTrue((table["godzina_utc"] - table["dane_do_utc"] == timedelta(hours=self.h)).all())
        self.assertTrue((table["godzina_utc"] - table["dane_od_utc"] == timedelta(hours=4 * self.h - 1)).all())
        series = hm.day_series(table, source=self.source)
        self.assertEqual(series[delta.STATION].n_unique(), 3)
        with self.assertRaises(ValueError):
            hm.draw(self.test, len(STATIONS) + 1)

    def test_leak_check_rejects_overlap(self):
        hour = pl.col(delta.TIME) - pl.lit(START)
        test_keys = self.train_keys.filter(hour >= pl.duration(hours=200)).select(gold.KEY_COLUMNS)
        late = self.train_keys.filter(hour >= pl.duration(hours=210)).with_columns(
            (pl.col(delta.TIME) + pl.duration(hours=25)).alias(delta.TIME))
        with self.assertRaises(ValueError):
            hm.leak_check(late, test_keys, 6)


if __name__ == "__main__":
    unittest.main()
