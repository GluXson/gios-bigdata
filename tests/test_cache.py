import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from scripts import cache


class CacheTests(unittest.TestCase):
    def test_fingerprint_follows_data(self):
        frame = pl.DataFrame({"a": [1.0, 2.0, None], "b": ["x", "y", "z"]})
        self.assertEqual(cache.fingerprint(frame), cache.fingerprint(frame.clone()))
        self.assertNotEqual(cache.fingerprint(frame), cache.fingerprint(frame.with_columns(pl.col("a").fill_null(0.0))))
        self.assertNotEqual(cache.fingerprint(frame), cache.fingerprint(frame.reverse()))

    def test_second_call_loads_from_disk_without_running_builder(self):
        calls = []

        def builder():
            calls.append(1)
            return {"values": np.arange(5)}

        with tempfile.TemporaryDirectory() as tmp:
            first, hit_first = cache.cached("model a", ["x", 1], builder, directory=tmp)
            second, hit_second = cache.cached("model a", ["x", 1], builder, directory=tmp)
            self.assertFalse(hit_first)
            self.assertTrue(hit_second)
            self.assertEqual(len(calls), 1)
            np.testing.assert_array_equal(first["values"], second["values"])
            self.assertEqual(list(Path(tmp).glob("*.part")), [])

    def test_changed_configuration_rebuilds(self):
        calls = []

        def builder():
            calls.append(1)
            return len(calls)

        with tempfile.TemporaryDirectory() as tmp:
            cache.cached("m", {"features": ["a"], "seed": 1}, builder, directory=tmp)
            value, hit = cache.cached("m", {"features": ["a", "b"], "seed": 1}, builder, directory=tmp)
            self.assertFalse(hit)
            self.assertEqual(value, 2)

    def test_disabled_cache_never_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            value, hit = cache.cached("m", [1], lambda: 5, enabled=False, directory=tmp)
            self.assertEqual((value, hit), (5, False))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_clear_removes_cached_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache.cached("m", [1], lambda: 5, directory=tmp)
            self.assertEqual(cache.clear(tmp), 1)
            self.assertEqual(list(Path(tmp).glob("*.joblib")), [])


class ArtifactTests(unittest.TestCase):
    def test_roundtrip_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = cache.save_artifact("modele iteracja 2", {"a": np.arange(3)}, directory=tmp)
            self.assertEqual(path.name, "modele_iteracja_2.joblib")
            np.testing.assert_array_equal(cache.load_artifact("modele iteracja 2", directory=tmp)["a"], np.arange(3))
            cache.save_artifact("modele iteracja 2", {"a": 1}, directory=tmp)
            self.assertEqual(cache.load_artifact("modele iteracja 2", directory=tmp)["a"], 1)

    def test_missing_artifact_has_clear_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "Najpierw uruchom"):
                cache.load_artifact("brak", directory=tmp)

    def test_clear_removes_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache.save_artifact("x", 1, directory=tmp)
            self.assertEqual(cache.clear(directory=tmp), 1)


if __name__ == "__main__":
    unittest.main()
