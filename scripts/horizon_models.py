"""Modele 1 i 2 dla wybranego horyzontu prognozy h (notebook 12, punkt 2).

Prognoza PM2.5 w godzinie t z wyprzedzeniem h: ostatni znany pomiar to t-h, a modele widzą pomiary PM2.5
wyłącznie z okna 3·h godzin kończącego się na t-h, czyli t-4h+1 … t-h. Okno dzielimy na trzy bloki
po h godzin: b1 = t-2h+1 … t-h (najnowszy), b2 = t-3h+1 … t-2h, b3 = t-4h+1 … t-3h.
Dla h = 24 bloki to doby d1, d2 i d3 z delta_features.

Model 1 (przepis Iteracji 1): model bezpośredni na cechach Gold, w których pm25_lag24 zastępuje ostatni
znany pomiar pm25_ost (t-h), a pm25_lag168 odpada, bo leży poza oknem.
Model 2 (przepis Iteracji 2): model zmiany względem średniej bloku b1 na cechach Iteracji 2 liczonych
z bloków h-godzinnych; pm25_lag168 i lag168_do_d1 odpadają z tego samego powodu.
Pogoda, kalendarz, stacja i stagnacja są takie jak w Iteracjach 1 i 2 (pogoda w godzinie t to reanaliza).

Trening i test to te same wiersze (stacja, godzina) co zbiór delta z notebooka 10, więc przykłady
losowane z testu pochodzą z bloków czasowych, których modele nie widziały.
"""
from datetime import datetime, time, timedelta

import numpy as np
import polars as pl

try:
    from . import cache
    from . import delta_features as delta
    from . import gold_features as gold
    from . import model_pm25 as modeling
except ImportError:
    import cache
    import delta_features as delta
    import gold_features as gold
    import model_pm25 as modeling


HORIZONS = (1, 6, 24)
BLOCKS = 3
STATION, TIME, TARGET = delta.STATION, delta.TIME, delta.TARGET
BASE = modeling.HORIZON_BASE
SILVER_LAGS = ["pm25_lag24", "pm25_lag168"]

HISTORY = ["pm25_b1", "pm25_b2", "pm25_b3", "pm25_max_b1", "zmiana_b1_b2", "zmiana_b2_b3", "pm25_ost", "ost_do_b1"]
NEIGHBOR = ["sasiedzi_pm25_b1", "sasiedzi_do_b1"]
WEATHER_DELTA = ["temp_vs_b1", "temp_vs_okno", "wiatr_vs_b1", "wiatr_vs_okno", "wilg_vs_b1", "cisnienie_vs_b1"]
MODEL1_FEATURES = [c for c in gold.FEATURE_COLUMNS if c not in SILVER_LAGS] + ["pm25_ost"]
MODEL2_FEATURES = (
    HISTORY + NEIGHBOR + delta.STATION_ID + delta.SEASON + delta.CALENDAR_STATION
    + delta.WEATHER_NOW + WEATHER_DELTA + delta.STAGNATION
)
MODELS = {"Model 1": ("level", MODEL1_FEATURES), "Model 2": ("ratio", MODEL2_FEATURES)}


def window_hours(h):
    """Najstarsza i najnowsza godzina okna danych jako przesunięcie względem t: (4h-1, h)."""
    if isinstance(h, bool) or not isinstance(h, int) or h < 1:
        raise ValueError("Horyzont musi być dodatnią liczbą całkowitą godzin")
    oldest = (BLOCKS + 1) * h - 1
    if oldest > delta.MAX_PM25_WINDOW:
        raise ValueError(f"Okno t-{oldest} wychodzi poza embargo {delta.MAX_PM25_WINDOW} h podziału train/test")
    return oldest, h


def _past_mean(column, hours, shift):
    return pl.col(column).shift(shift).rolling_mean(hours, min_samples=max(1, hours // 2)).over(STATION)


def add_features(base, h):
    """Cechy modeli 1 i 2 dla horyzontu h; okna PM2.5 kończą się na t-h i nie sięgają dalej niż t-4h+1."""
    window_hours(h)
    base = base.sort(STATION, TIME).drop([c for c in SILVER_LAGS if c in base.columns])
    stations = base[STATION].unique().sort().to_list()
    known = pl.col(TARGET).shift(h)
    staged = base.with_columns(
        _past_mean(TARGET, h, h).alias("pm25_b1"),
        _past_mean(TARGET, h, 2 * h).alias("pm25_b2"),
        _past_mean(TARGET, h, 3 * h).alias("pm25_b3"),
        known.rolling_max(h, min_samples=max(1, h // 2)).over(STATION).alias("pm25_max_b1"),
        known.over(STATION).alias("pm25_ost"),
        _past_mean("temperature_2m", h, h).alias("_temp_b1"),
        _past_mean("temperature_2m", BLOCKS * h, h).alias("_temp_okno"),
        _past_mean("wind_speed_10m", h, h).alias("_wiatr_b1"),
        _past_mean("wind_speed_10m", BLOCKS * h, h).alias("_wiatr_okno"),
        _past_mean("relative_humidity_2m", h, h).alias("_wilg_b1"),
        _past_mean("surface_pressure", h, h).alias("_cisnienie_b1"),
        *delta.stagnation_expressions(),
    )
    staged = delta.add_neighbor_features(staged, column=BASE)
    solid = pl.col(BASE) >= delta.MIN_BASE
    result = staged.with_columns(
        pl.when(pl.col("pm25_b2") >= delta.MIN_BASE).then(pl.col("pm25_b1") / pl.col("pm25_b2") - 1.0).alias("zmiana_b1_b2"),
        pl.when(pl.col("pm25_b3") >= delta.MIN_BASE).then(pl.col("pm25_b2") / pl.col("pm25_b3") - 1.0).alias("zmiana_b2_b3"),
        pl.when(solid).then(pl.col("pm25_ost") / pl.col(BASE)).alias("ost_do_b1"),
        pl.when(solid).then(pl.col("sasiedzi_pm25_b1") / pl.col(BASE)).alias("sasiedzi_do_b1"),
        pl.col(STATION).cast(pl.Enum(stations)).alias(delta.STATION_CODE),
        *delta.season_expressions(),
        (pl.col("temperature_2m") - pl.col("_temp_b1")).alias("temp_vs_b1"),
        (pl.col("temperature_2m") - pl.col("_temp_okno")).alias("temp_vs_okno"),
        (pl.col("wind_speed_10m") - pl.col("_wiatr_b1")).alias("wiatr_vs_b1"),
        (pl.col("wind_speed_10m") - pl.col("_wiatr_okno")).alias("wiatr_vs_okno"),
        (pl.col("relative_humidity_2m") - pl.col("_wilg_b1")).alias("wilg_vs_b1"),
        (pl.col("surface_pressure") - pl.col("_cisnienie_b1")).alias("cisnienie_vs_b1"),
    )
    return result.drop([c for c in result.columns if c.startswith("_")]).sort(STATION, TIME)


def leak_check(train, test, h):
    """Żadna godzina z okna danych wiersza treningowego (t-h … t-4h+1) nie może należeć do testu."""
    train_h, test_h = np.unique(delta.epoch_hours(train)), np.unique(delta.epoch_hours(test))
    if np.intersect1d(train_h, test_h).size:
        raise ValueError("Wspólne godziny między zbiorem treningowym i testowym")
    oldest, newest = window_hours(h)
    for lag in range(newest, oldest + 1):
        if np.isin(train_h - lag, test_h).any():
            raise ValueError(f"Cechy treningowe używają godzin testowych (okno t-{lag})")


def build_frames(h, train_keys, test_keys, source=delta.SOURCE):
    """Cechy dla horyzontu h na pełnej siatce silver, przycięte do wierszy (stacja, godzina) treningu i testu.

    Zostają wiersze ze znanym celem i bazą b1 >= MIN_BASE, bo model 2 przewiduje stosunek do b1.
    """
    columns = list(dict.fromkeys([*gold.KEY_COLUMNS, TARGET, *gold.FEATURE_COLUMNS]))
    base = pl.scan_parquet(source).select(columns).sort(gold.KEY_COLUMNS).collect()
    delta.validate_grid(base)
    frame = (
        add_features(base, h)
        .filter(pl.col(TARGET).is_not_null() & (pl.col(BASE) >= delta.MIN_BASE))
        .with_columns(
            pl.col("typ_stacji").cast(gold.STATION_TYPE_ENUM),
            pl.col("typ_obszaru").cast(gold.AREA_TYPE_ENUM),
        )
    )
    keys = gold.KEY_COLUMNS
    train = frame.join(train_keys.select(keys), on=keys, how="semi")
    test = frame.join(test_keys.select(keys), on=keys, how="semi")
    if train.is_empty() or test.is_empty():
        raise ValueError(f"Brak wierszy treningu lub testu dla horyzontu {h} h")
    leak_check(train, test, h)
    return train, test


def fit_models(train, h, params=None, stages=None, seed=modeling.DEFAULT_SEED, use_cache=True, directory=None):
    """Uczy albo wczytuje z cache model 1 i model 2 dla horyzontu h.

    Model 1 ma domyślne hiperparametry (jak Iteracja 1), model 2 dostaje `params` ze strojenia (jak Iteracja 2).
    Klucz cache zawiera odcisk danych uczących, więc zmiana zbioru albo cech uczy modele od nowa.
    Zwraca ({nazwa: model}, {nazwa: True, jeśli wczytany z cache}).
    """
    models, loaded = {}, {}
    for name, (kind, features) in MODELS.items():
        settings = params if kind == "ratio" else None
        data = train.select(*gold.KEY_COLUMNS, TARGET, *features)
        key = {"horyzont": h, "rodzaj": kind, "cechy": features, "parametry": settings,
               "etapy": stages, "ziarno": seed, "dane": cache.fingerprint(data)}

        def build(kind=kind, features=features, settings=settings, data=data):
            if kind == "ratio":
                return modeling.train_ratio_model(data, features, weight_power=1.0, params=settings,
                                                  seed=seed, stages=stages, base=BASE)
            return modeling.train_level_model(data, features, params=settings, seed=seed, stages=stages)

        models[name], loaded[name] = cache.cached(f"horyzont{h}h-{name}", key, build,
                                                  enabled=use_cache, directory=directory)
    return models, loaded


def draw(test, n=3, seed=None):
    """Losuje n różnych stacji i dla każdej jedną godzinę z testu; zwraca (wiersze, ziarno losowania)."""
    if seed is None:
        seed = int(np.random.default_rng().integers(1_000_000))
    rng = np.random.default_rng(seed)
    stations = test[STATION].unique().sort().to_list()
    if len(stations) < n:
        raise ValueError(f"W teście jest tylko {len(stations)} stacji, a potrzeba {n}")
    rows = []
    for station in rng.choice(stations, size=n, replace=False).tolist():
        part = test.filter(pl.col(STATION) == station)
        rows.append(part.slice(int(rng.integers(part.height)), 1))
    return pl.concat(rows), seed


def predict(models, rows):
    """Prognozy PM2.5 każdego modelu dla podanych wierszy cech: {nazwa: numpy}."""
    result = {}
    for name, model in models.items():
        kind, features = MODELS[name]
        if kind == "ratio":
            result[name] = modeling.predict_level(model, rows, features)
        else:
            result[name] = modeling.predict_direct(model, rows, features)
    return result


def forecast_table(models, rows, h):
    """Tabela: stacja, godzina docelowa, okno danych, ostatni znany pomiar, prognozy modeli i wartość rzeczywista."""
    oldest, newest = window_hours(h)
    actual = rows[TARGET].to_numpy().astype(float)
    columns = []
    for name, pred in predict(models, rows).items():
        label = name.lower().replace(" ", "_")
        columns += [pl.Series(label, pred).round(1), pl.Series(f"blad_{label}", np.abs(pred - actual)).round(1)]
    return rows.select(
        pl.col(STATION).alias("stacja"),
        pl.col(TIME).alias("godzina_utc"),
        (pl.col(TIME) - pl.duration(hours=oldest)).alias("dane_od_utc"),
        (pl.col(TIME) - pl.duration(hours=newest)).alias("dane_do_utc"),
        pl.col("pm25_ost").round(1).alias("ostatni_pomiar"),
    ).with_columns(
        *[c for c in columns if not c.name.startswith("blad_")],
        pl.Series("rzeczywiste", actual).round(1),
        *[c for c in columns if c.name.startswith("blad_")],
    )


def day_series(table, source=delta.SOURCE):
    """Pomiary PM2.5 wylosowanych stacji od początku okna danych (albo od północy UTC) do końca dnia godziny t."""
    parts = []
    for row in table.iter_rows(named=True):
        day = datetime.combine(row["godzina_utc"].date(), time())
        start = min(row["dane_od_utc"], day)
        end = day + timedelta(hours=23)
        parts.append(
            pl.scan_parquet(source)
            .select(*gold.KEY_COLUMNS, TARGET)
            .filter((pl.col(STATION) == row["stacja"]) & pl.col(TIME).is_between(start, end))
            .collect()
        )
    return pl.concat(parts).sort(gold.KEY_COLUMNS)
