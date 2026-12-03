"""Symulator prognozy PM2.5 z wyprzedzeniem 24 h dla zadanej stacji i godziny docelowej.

Cechy są liczone tak samo jak przy uczeniu (delta_features.add_features), ale tylko dla wycinka:
stacja docelowa i jej najbliższe stacje (cecha sąsiadów), okno HISTORY_HOURS godzin kończące się na t.
Dzięki temu jedna prognoza trwa ułamek sekundy i nie wymaga godziny t w zbiorze uczącym ani testowym.

Scenariusz pogody (overrides) zastępuje surową pogodę stacji docelowej w ostatnich `hours` godzinach
do t włącznie; cechy pogodowe silver (wiatr_u/v, zmiany ciśnienia i temperatury, opady, stopniodni)
są wtedy przeliczane od nowa, więc cały wiersz cech pozostaje spójny. Pomiary PM2.5 do t-24 się nie zmieniają.
"""
from datetime import datetime, timedelta
from functools import lru_cache
from time import perf_counter

import numpy as np
import polars as pl

try:
    from . import delta_features as delta
    from . import gold_features as gold
    from . import model_pm25 as modeling
    from . import silver_features
except ImportError:
    import delta_features as delta
    import gold_features as gold
    import model_pm25 as modeling
    import silver_features


HISTORY_HOURS = 240
RAW_WEATHER = (
    "temperature_2m", "relative_humidity_2m", "precipitation",
    "surface_pressure", "wind_speed_10m", "wind_direction_10m",
)
COLUMNS = list(dict.fromkeys([*gold.KEY_COLUMNS, delta.TARGET, *gold.FEATURE_COLUMNS, "wind_direction_10m"]))


@lru_cache(maxsize=4)
def _stations(source):
    """Współrzędne wszystkich stacji (kolejność alfabetyczna, jak w kategorii stacja_kat przy uczeniu)."""
    return (
        pl.scan_parquet(source)
        .group_by(delta.STATION)
        .agg(pl.col("siatka_szerokosc").first(), pl.col("siatka_dlugosc").first())
        .sort(delta.STATION)
        .collect()
    )


def _as_time(when):
    value = datetime.fromisoformat(when) if isinstance(when, str) else when
    if not isinstance(value, datetime):
        raise TypeError("when musi być datetime albo tekstem ISO, np. '2024-12-28 22:00'")
    if value.tzinfo is not None:
        raise ValueError("Podaj czas UTC bez strefy (tak jak data_czas_utc w danych)")
    return value.replace(minute=0, second=0, microsecond=0)


def scenario_features(station, when, overrides=None, hours=24, source=delta.SOURCE):
    """Wiersz cech dla stacji i godziny docelowej t (UTC), opcjonalnie z podmienioną pogodą."""
    when = _as_time(when)
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(RAW_WEATHER)
    if unknown:
        raise ValueError(f"Scenariusz może zmieniać tylko {RAW_WEATHER}, nie {sorted(unknown)}")
    if overrides and not 1 <= hours <= 24:
        raise ValueError("hours musi leżeć w przedziale 1..24 (pogoda od t-23 do t)")

    coords = _stations(str(source))
    names = coords[delta.STATION].to_list()
    if station not in names:
        raise ValueError(f"Nieznana stacja {station}")
    _, order = delta.neighbor_index(coords)
    chosen = [station, *(names[i] for i in order[names.index(station)])]

    start = when - timedelta(hours=HISTORY_HOURS)
    base = (
        pl.scan_parquet(source)
        .select(COLUMNS)
        .filter(pl.col(delta.STATION).is_in(chosen) & pl.col(delta.TIME).is_between(start, when))
        .sort(gold.KEY_COLUMNS)
        .collect()
    )
    if base.filter((pl.col(delta.STATION) == station) & (pl.col(delta.TIME) == when)).is_empty():
        raise ValueError(f"Brak godziny {when} dla stacji {station} w danych silver")

    if overrides:
        changed = (pl.col(delta.STATION) == station) & (pl.col(delta.TIME) > when - timedelta(hours=hours))
        base = base.with_columns(
            pl.when(changed).then(pl.lit(float(value))).otherwise(pl.col(name)).alias(name)
            for name, value in overrides.items()
        ).with_columns(silver_features.weather_features())

    delta.validate_grid(base)
    features = delta.add_features(base.drop("wind_direction_10m")).filter(
        (pl.col(delta.STATION) == station) & (pl.col(delta.TIME) == when)
    )
    return features.with_columns(
        pl.col(delta.STATION_CODE).cast(pl.String).cast(pl.Enum(names)),
        pl.col("typ_stacji").cast(gold.STATION_TYPE_ENUM),
        pl.col("typ_obszaru").cast(gold.AREA_TYPE_ENUM),
    )


def _predict(model, row):
    kind = getattr(model, "kind_", None)
    if kind not in ("ratio", "level"):
        raise ValueError("Model musi pochodzić z train_ratio_model, train_level_model albo train_quantile_model")
    features = list(model.feature_names_in_)
    if kind == "ratio":
        return float(modeling.predict_level(model, row, features)[0])
    return float(modeling.predict_direct(model, row, features)[0])


def simulate(station, when, models, overrides=None, hours=24, threshold=35.0, source=delta.SOURCE):
    """Prognoza PM2.5 na godzinę t dla każdego modelu ze słownika {nazwa: model}.

    Zwraca tabelę: prognoza, zmiana względem średniej z ostatniej znanej doby, alarm (prognoza >= threshold)
    i wartość rzeczywista, jeśli jest znana, a pogoda nie była zmieniana.
    """
    started = perf_counter()
    row = scenario_features(station, when, overrides, hours, source)
    record = row.row(0, named=True)
    d1 = record[delta.BASE]
    actual = None if overrides else record[delta.TARGET]
    results = []
    for name, model in models.items():
        prediction = _predict(model, row)
        results.append({
            "model": name,
            "stacja": station,
            "godzina_utc": record[delta.TIME],
            "srednia_ostatniej_doby": None if d1 is None else round(d1, 1),
            "prognoza": round(prediction, 1),
            "zmiana_proc": None if not d1 else round(100.0 * (prediction / d1 - 1.0), 1),
            "alarm": prediction >= threshold,
            "rzeczywiste": None if actual is None else round(actual, 1),
        })
    elapsed = round(1000.0 * (perf_counter() - started), 1)
    scenario = "pogoda z reanalizy" if not overrides else ", ".join(f"{k}={v}" for k, v in overrides.items())
    return pl.DataFrame(results).with_columns(
        pl.lit(scenario).alias("scenariusz"),
        pl.lit(elapsed).alias("czas_ms"),
    )
