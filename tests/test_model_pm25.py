import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from scripts import delta_features as delta
from scripts import model_pm25 as modeling

START = datetime(2024, 1, 1)

TINY = {
    "learning_rate": 0.2, "trees_per_cycle": 5, "max_cycles": 3, "patience": 2,
    "refine_rounds": 1, "refine_trees": 3, "refine_min_shortfall": 0.0,
    "val_share": 0.25, "val_block_hours": 48, "embargo_hours": 24, "refit_full": True,
}


def make_frame(hours=200, stations=("A", "B"), start=START):
    rows = []
    for si, station in enumerate(stations):
        for i in range(hours):
            rows.append({
                "kod_stacji": station,
                "data_czas_utc": start + timedelta(hours=i),
                "pm25": float(i + 1) + 1000 * si,
                "temperature_2m": float(i % 24),
                "wind_speed_10m": float(i % 10),
                "relative_humidity_2m": 50.0,
                "surface_pressure": 1000.0 + (i % 5),
                "siatka_szerokosc": 50.0 + 0.1 * si,
                "siatka_dlugosc": 19.0 + 0.1 * si,
                "typ_stacji": "tlo",
            })
    return pl.DataFrame(rows)


def row(frame, station, index):
    return frame.filter(pl.col("kod_stacji") == station).row(index, named=True)


class DeltaFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.frame = delta.add_features(make_frame(hours=400, stations=("A", "B", "C")))

    def test_day_windows_end_at_t_minus_24(self):
        r = row(self.frame, "A", 120)
        self.assertAlmostEqual(r["pm25_d1"], np.mean(np.arange(74, 98)))
        self.assertAlmostEqual(r["pm25_d2"], np.mean(np.arange(50, 74)))
        self.assertAlmostEqual(r["pm25_d3"], np.mean(np.arange(26, 50)))
        self.assertAlmostEqual(r["pm25_max_d1"], 97.0)
        self.assertAlmostEqual(r["zmiana_d1_d2"], r["pm25_d1"] / r["pm25_d2"] - 1)
        self.assertAlmostEqual(r[delta.RATIO], r["pm25"] / r["pm25_d1"])

    def test_three_day_base_ends_at_t_minus_24(self):
        r = row(self.frame, "A", 120)
        self.assertAlmostEqual(r[delta.BASE_3D], np.mean(np.arange(26, 98)))
        early = row(self.frame, "A", 50)
        self.assertAlmostEqual(early[delta.BASE_3D], early["pm25_d1"])

    def test_long_lags_and_ratios(self):
        r = row(self.frame, "A", 200)
        self.assertAlmostEqual(r["pm25_lag24"], 177.0)
        self.assertAlmostEqual(r["pm25_lag168"], 33.0)
        self.assertAlmostEqual(r["lag24_do_d1"], r["pm25_lag24"] / r["pm25_d1"])
        self.assertAlmostEqual(r["lag168_do_d1"], r["pm25_lag168"] / r["pm25_d1"])

    def test_windows_do_not_cross_stations(self):
        b = self.frame.filter(pl.col("kod_stacji") == "B")
        self.assertEqual(b["pm25_d1"][:35].null_count(), 35)
        self.assertEqual(b["pm25_lag168"][:168].null_count(), 168)

    def test_neighbors_use_other_stations_at_same_hour(self):
        r = row(self.frame, "A", 150)
        self.assertAlmostEqual(r["sasiedzi_pm25_d1"], r["pm25_d1"] + 1500.0)
        self.assertAlmostEqual(r["sasiedzi_do_d1"], r["sasiedzi_pm25_d1"] / r["pm25_d1"])

    def test_single_station_has_no_neighbors(self):
        frame = delta.add_features(make_frame(hours=100, stations=("A",)))
        self.assertEqual(frame["sasiedzi_pm25_d1"].null_count(), frame.height)

    def test_station_code_is_enum_with_sorted_categories(self):
        self.assertEqual(self.frame[delta.STATION_CODE].dtype, pl.Enum(["A", "B", "C"]))

    def test_season_features_in_winter(self):
        r = row(self.frame, "A", 100)
        self.assertTrue(r["sezon_grzewczy"])
        self.assertEqual(r["pora_roku"], "zima")
        for name in ("dzien_roku_sin", "dzien_roku_cos"):
            self.assertTrue(self.frame[name].is_between(-1.0, 1.0).all())

    def test_season_features_in_summer(self):
        frame = delta.add_features(make_frame(hours=100, stations=("A",), start=datetime(2024, 7, 1)))
        r = row(frame, "A", 50)
        self.assertFalse(r["sezon_grzewczy"])
        self.assertEqual(r["pora_roku"], "lato")

    def test_heating_mask_follows_months(self):
        frame = make_frame(hours=24, stations=("A",), start=datetime(2024, 4, 30, 12))
        mask = delta.heating_mask(frame)
        months = frame["data_czas_utc"].dt.month().to_list()
        self.assertEqual(mask.tolist(), [m in delta.HEATING_MONTHS for m in months])
        self.assertTrue(mask.any() and not mask.all())

    def test_feature_lists_have_no_duplicates(self):
        self.assertEqual(len(delta.FEATURES_ALL), len(set(delta.FEATURES_ALL)))
        self.assertTrue(set(delta.SEASON) <= set(delta.FEATURES_ALL))


class LeakCheckTests(unittest.TestCase):
    def setUp(self):
        self.frame = make_frame(hours=400, stations=("A",))

    def test_rejects_shared_hours(self):
        with self.assertRaises(ValueError):
            delta.leak_check(self.frame.slice(0, 10), self.frame.slice(5, 10))

    def test_rejects_history_window_in_test(self):
        with self.assertRaisesRegex(ValueError, "okno t-30"):
            delta.leak_check(self.frame.slice(100, 1), self.frame.slice(70, 1))

    def test_rejects_long_lag_window_in_test(self):
        with self.assertRaisesRegex(ValueError, "okno t-168"):
            delta.leak_check(self.frame.slice(300, 1), self.frame.slice(132, 1))

    def test_accepts_separated_blocks(self):
        delta.leak_check(self.frame.slice(300, 10), self.frame.slice(0, 50))


class StagedTrainingTests(unittest.TestCase):
    FEATURES = ["pm25_d1", "zmiana_d1_d2", "temp_vs_d1", "godziny_ciszy_24h", "pm25_lag24", "sasiedzi_pm25_d1"]
    PARAMS = {"min_samples_leaf": 5, "max_leaf_nodes": 15}

    def setUp(self):
        full = delta.add_features(make_frame(hours=600, stations=("A", "B", "C")))
        self.frame = full.filter(pl.col(delta.RATIO).is_not_null())

    def test_validation_split_is_separated_by_embargo(self):
        fit, val, purged = modeling.validation_split(self.frame, TINY, seed=1)
        fit_h, val_h = delta.epoch_hours(fit), delta.epoch_hours(val)
        self.assertEqual(np.intersect1d(fit_h, val_h).size, 0)
        for gap in range(1, TINY["embargo_hours"] + 1):
            self.assertFalse(np.isin(fit_h - gap, val_h).any())
        self.assertGreaterEqual(purged, 0)
        self.assertEqual(fit.height + val.height + purged, self.frame.height)

    def test_validation_covers_every_quarter(self):
        span = delta.add_features(make_frame(hours=24 * 120, stations=("A", "B"), start=datetime(2024, 1, 15)))
        span = span.filter(pl.col(delta.RATIO).is_not_null())
        _, val, _ = modeling.validation_split(span, TINY, seed=1)
        self.assertEqual(sorted(val[delta.TIME].dt.quarter().unique().to_list()), [1, 2])

    def test_ratio_model_runs_all_stages(self):
        model = modeling.train_ratio_model(self.frame, self.FEATURES, params=self.PARAMS, stages=TINY)
        stages = model.history_["etap"].to_list()
        self.assertIn("cykl", stages)
        self.assertIn("weryfikacja", stages)
        self.assertIn("dotrenowanie", stages)
        self.assertEqual(stages[-1], "refit")
        self.assertNotIn("kalibracja", stages)
        summary = modeling.training_summary(model)
        self.assertGreaterEqual(summary["cykle"], 1)
        self.assertEqual(summary["drzewa"], model.n_iter_)

    def test_calibration_stage_runs_without_refit(self):
        stages = {**TINY, "refit_full": False}
        model = modeling.train_ratio_model(self.frame, self.FEATURES, params=self.PARAMS, stages=stages)
        self.assertIn("kalibracja", model.history_["etap"].to_list())
        self.assertIsNotNone(model.val_level_pred_)

    def test_ratio_model_reconstructs_level_without_calibrator(self):
        model = modeling.train_ratio_model(self.frame, self.FEATURES, params=self.PARAMS, stages=TINY)
        ratio = modeling.predict_ratio(model, self.frame, self.FEATURES)
        level = modeling.predict_level(model, self.frame, self.FEATURES)
        self.assertTrue((ratio >= 0).all())
        np.testing.assert_allclose(level, ratio * self.frame[delta.BASE].to_numpy())

    def test_ratio_model_with_three_day_base(self):
        model = modeling.train_ratio_model(self.frame, self.FEATURES, params=self.PARAMS, stages=TINY,
                                           base=delta.BASE_3D)
        self.assertEqual(model.base_, delta.BASE_3D)
        ratio = modeling.predict_ratio(model, self.frame, self.FEATURES)
        level = modeling.predict_level(model, self.frame, self.FEATURES)
        np.testing.assert_allclose(level, ratio * np.maximum(self.frame[delta.BASE_3D].to_numpy(), delta.MIN_BASE))

    def test_unknown_base_is_rejected(self):
        with self.assertRaises(ValueError):
            modeling.train_ratio_model(self.frame, self.FEATURES, stages=TINY, base="pm25_lag24")

    def test_balanced_ratio_model_trains_and_keeps_option(self):
        model = modeling.train_ratio_model(self.frame, self.FEATURES, params=self.PARAMS, stages=TINY, balance=1.0)
        self.assertEqual(model.balance_, 1.0)
        self.assertIsNone(model.calibrator_)
        self.assertTrue((modeling.predict_level(model, self.frame, self.FEATURES) >= 0).all())

    def test_level_model_uses_same_process(self):
        model = modeling.train_level_model(self.frame, self.FEATURES, params=self.PARAMS, stages=TINY)
        pred = modeling.predict_direct(model, self.frame, self.FEATURES)
        self.assertEqual(len(pred), self.frame.height)
        self.assertTrue((pred >= 0).all())
        self.assertIn("cykl", model.history_["etap"].to_list())

    def test_quantile_model_uses_pinball_and_no_calibration(self):
        model = modeling.train_quantile_model(self.frame, self.FEATURES, 0.8, params=self.PARAMS, stages=TINY)
        cycles = model.history_.filter(pl.col("etap") == "cykl")
        self.assertEqual(cycles["pinball_val"].null_count(), 0)
        self.assertIsNone(model.calibrator_)
        pred = modeling.predict_level(model, self.frame, self.FEATURES)
        coverage = modeling.quantile_coverage(self.frame[modeling.gold.TARGET].to_numpy(), pred)
        self.assertGreater(coverage, 0.0)
        self.assertLessEqual(coverage, 100.0)

    def test_alert_policy_requires_validation_predictions(self):
        model = modeling.train_ratio_model(self.frame, self.FEATURES, params=self.PARAMS, stages=TINY)
        with self.assertRaises(ValueError):
            modeling.alert_policy(model)

    def test_select_features_keeps_protected_features(self):
        stages = {"learning_rate": 0.2, "trees_per_cycle": 5, "max_cycles": 2, "val_share": 0.25,
                  "val_block_hours": 48, "embargo_hours": 24}
        features = self.FEATURES + ["sezon_grzewczy", "dzien_roku_sin"]
        selected, report, summary = modeling.select_features(
            self.frame, features, kind="ratio", weight_power=1.0, params=self.PARAMS,
            stages=stages, rounds=2, tolerance=0.5,
        )
        for name in (delta.BASE, "sezon_grzewczy", "dzien_roku_sin"):
            self.assertIn(name, selected)
        self.assertTrue(set(selected) <= set(features))
        self.assertEqual(summary["cechy_przed"], len(features))
        self.assertEqual(summary["cechy_po"], len(selected))

    def test_seasonal_models_route_rows_by_heating_season(self):
        span = delta.add_features(make_frame(hours=1500, stations=("A", "B", "C"), start=datetime(2024, 4, 10)))
        span = span.filter(pl.col(delta.RATIO).is_not_null())
        models = modeling.train_seasonal_models(
            span, self.FEATURES, kind="ratio", weight_power=1.0, params=self.PARAMS, stages=TINY
        )
        self.assertEqual(set(models), {True, False})
        pred = modeling.predict_seasonal(models, span, self.FEATURES, kind="ratio")
        self.assertEqual(len(pred), span.height)
        self.assertTrue((pred >= 0).all())
        heating = delta.heating_mask(span)
        direct = modeling.predict_level(models[True], span.filter(pl.Series(heating)), self.FEATURES)
        np.testing.assert_allclose(pred[heating], direct)

    def test_unknown_stage_parameter_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nieznane parametry"):
            modeling.train_ratio_model(self.frame, self.FEATURES, stages={"foo": 1})

    def test_rejects_leakage_and_target_features(self):
        for bad in ("pm25_lag1", delta.RATIO, "pm25"):
            with self.assertRaisesRegex(ValueError, "niedozwolone"):
                modeling.train_ratio_model(self.frame, ["pm25_d1", bad], stages=TINY)


class MechanismTests(unittest.TestCase):
    def make_task(self):
        rng = np.random.default_rng(1)
        n, cut = 6000, 4800
        x = rng.normal(size=(n, 4))
        base = np.exp(rng.normal(2.3, 0.6, n))
        ratio = np.exp(0.5 * x[:, 0] - 0.3 * x[:, 1] + rng.normal(0, 0.25, n))
        level = base * ratio
        return modeling.Task(
            x_fit=x[:cut], y_fit=ratio[:cut], level_fit=level[:cut], weights_fit=modeling.weights(base[:cut], 1.0),
            x_val=x[cut:], level_val=level[cut:], scale_val=base[cut:],
            fold_val=(np.arange(n - cut) // 200) % 2,
        ), x[cut:], base[cut:], level[cut:]

    def test_calibration_is_accepted_for_underfitted_model(self):
        task, x_val, base_val, level_val = self.make_task()
        stages = {"learning_rate": 0.03, "trees_per_cycle": 10, "max_cycles": 2, "refine_rounds": 0}
        model = modeling.fit_staged(task, {"min_samples_leaf": 20, "categorical_features": None}, stages, seed=1)
        self.assertIsNotNone(model.calibrator_)
        raw = np.clip(model.predict(x_val), 0.0, None) * base_val
        calibrated = model.calibrator_.predict(raw)
        self.assertLess(np.sqrt(np.mean((calibrated - level_val) ** 2)), np.sqrt(np.mean((raw - level_val) ** 2)))

    def test_alert_threshold_reaches_target_recall(self):
        rng = np.random.default_rng(2)
        truth = np.abs(rng.normal(30, 20, 5000))
        score = truth + rng.normal(0, 5, 5000)
        threshold = modeling.alert_threshold(truth, score, level=35.0, target_recall=0.8)
        metrics = modeling.alarm_metrics(truth, score, threshold, level=35.0)
        self.assertAlmostEqual(metrics["recall_proc"], 80.0, delta=1.0)

    def test_alert_threshold_needs_enough_episodes(self):
        with self.assertRaises(ValueError):
            modeling.alert_threshold([1.0, 2.0, 40.0], [1.0, 2.0, 40.0])

    def test_weak_features_respects_protection_and_noise(self):
        weak = modeling.weak_features(
            ["a", "b", "c", "d"], [0.85, 0.05, 0.0004, 0.00001], [0.04, 0.001, 0.0003, 0.00001], protect=("d",)
        )
        self.assertEqual(weak, ["c"])

    def test_month_of_handles_month_boundary(self):
        hours = np.array([np.datetime64("2024-03-31T23", "h"), np.datetime64("2024-04-01T00", "h")]).astype("int64")
        self.assertEqual(modeling.month_of(hours).tolist(), [3, 4])

    def test_season_features_are_protected_from_selection(self):
        for name in ("sezon_grzewczy", "pora_roku", "dzien_roku_sin", "dzien_roku_cos", "miesiac", delta.BASE):
            self.assertIn(name, modeling.PROTECTED)


class BalanceWeightsTests(unittest.TestCase):
    LEVEL = np.array([5.0] * 70 + [20.0] * 20 + [50.0] * 8 + [100.0] * 2)

    def test_zero_means_no_weights(self):
        self.assertIsNone(modeling.balance_weights(self.LEVEL, 0.0))

    def test_full_balance_gives_equal_bin_totals(self):
        w = modeling.balance_weights(self.LEVEL, 1.0)
        totals = [w[modeling.bin_index(self.LEVEL) == b].sum() for b in range(4)]
        np.testing.assert_allclose(totals, totals[0])
        self.assertAlmostEqual(w.mean(), 1.0)

    def test_partial_balance_lies_between(self):
        w = modeling.balance_weights(self.LEVEL, 0.5)
        share_top = w[self.LEVEL > 75].sum() / w.sum()
        self.assertTrue(0.02 < share_top < 0.25)

    def test_out_of_range_is_rejected(self):
        with self.assertRaises(ValueError):
            modeling.balance_weights(self.LEVEL, 1.5)


class MetricsTests(unittest.TestCase):
    def test_regression_metrics(self):
        m = modeling.regression_metrics([1.0, 2.0], [1.0, 2.0], "x", 3)
        self.assertEqual((m["MAE"], m["RMSE"], m["R2"]), (0.0, 0.0, 1.0))

    def test_change_metrics(self):
        c = modeling.change_metrics([1.5, 0.5, 1.02, 1.4], [1.2, 0.8, 1.0, 0.9])
        self.assertEqual(c["kierunek_proc"], 66.7)
        self.assertEqual(c["MAE_zmiany_pp"], 28.0)

    def test_weights_are_normalized(self):
        w = modeling.weights([1.0, 2.0, 3.0], 2)
        self.assertAlmostEqual(float(w.mean()), 1.0)
        self.assertIsNone(modeling.weights([1.0], 0))

    def test_bin_index_matches_edges(self):
        self.assertEqual(modeling.bin_index([5, 15, 34.9, 35, 74, 75]).tolist(), [0, 1, 1, 2, 2, 3])

    def test_diagnostics_cover_all_rows(self):
        frame = delta.add_features(make_frame(hours=200)).filter(pl.col(delta.RATIO).is_not_null())
        diag = modeling.diagnostics(frame, frame["pm25"].to_numpy() * 1.1, min_station_rows=1)
        for key in ("by_pm25_bin", "by_pred_bin", "by_change", "by_quarter", "by_heating", "by_station_type", "by_station"):
            self.assertEqual(int(diag[key]["n"].sum()), frame.height)


if __name__ == "__main__":
    unittest.main()
