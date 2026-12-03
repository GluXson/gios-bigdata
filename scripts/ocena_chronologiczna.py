"""Ocena chronologiczna (rolling origin) modeli PM2.5 na 2025 r. i eksperymenty na Iteracji 2.

Test Gold to losowe bloki z całego okresu, więc model uczy się na danych sprzed i po bloku testowym.
Tu dla każdego kwartału 2025 (origin) model uczy się tylko na etykietach znanych w chwili prognozy
(godziny < origin − 24 h) i prognozuje cały kwartał, jak w prawdziwym użyciu (FPP3 §5.10).
Przepisy Iteracji 1 i 2 (cechy, hiperparametry, etapy uczenia) pochodzą z artefaktu notebooka 10.
"""
from datetime import datetime, timedelta

import polars as pl

try:
    from . import cache
    from . import delta_features as delta
    from . import gold_features as gold
    from . import model_pm25 as modeling
    from .bronze_openmeteo import ERA5_BRONZE_PATH
    from .download_openmeteo import ERA5_HOURLY
except ImportError:
    import cache
    import delta_features as delta
    import gold_features as gold
    import model_pm25 as modeling
    from bronze_openmeteo import ERA5_BRONZE_PATH
    from download_openmeteo import ERA5_HOURLY

KEY = gold.KEY_COLUMNS
TARGET = gold.TARGET
HORIZON = timedelta(hours=delta.HORIZON)
ERA5 = list(ERA5_HOURLY)
L1 = {"loss": "absolute_error"}
# Kalibracja izotoniczna dopasowuje średnią, a strata L1 celuje w medianę, więc przy L1 ją wyłączamy.
NO_CALIBRATION = {"calibrate": False}


def quarter_origins(year):
    return [datetime(year, month, 1) for month in (1, 4, 7, 10)]


def recipes(artifact):
    """Iteracje 1 i 2 z notebooka 10 oraz eksperymenty na Iteracji 2: (rodzaj, cechy, hiperparametry, etapy)."""
    full, params = artifact["etapy"]["pelne"], artifact["hiperparametry"]
    it1, it2 = list(artifact["cechy"]["iteracja1"]), list(artifact["cechy"]["iteracja2"])
    return {
        "Iteracja 1: model bezpośredni": ("level", it1, None, full),
        "Iteracja 2: model zmiany": ("ratio", it2, params, full),
        "E1: It2 + strata L1": ("ratio", it2, {**params, **L1}, {**full, **NO_CALIBRATION}),
        "E2: It2 + pogoda ERA5": ("ratio", it2 + ERA5, params, full),
        "E3: It2 + L1 + ERA5": ("ratio", it2 + ERA5, {**params, **L1}, {**full, **NO_CALIBRATION}),
    }


def with_era5(frame, path=ERA5_BRONZE_PATH):
    """Dołącza zmienne ERA5 dla stacji i godziny t (reanaliza, jak pozostała pogoda w projekcie)."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Brak {path.name}. Uruchom: python -m scripts.download_openmeteo era5, "
            "potem python -m scripts.bronze_openmeteo era5"
        )
    era5 = pl.read_parquet(path).select(*KEY, *ERA5)
    out = frame.join(era5, on=KEY, how="left", validate="m:1", maintain_order="left")
    if out.select(pl.all_horizontal(pl.col(ERA5).is_null()).all()).item():
        raise ValueError("Brak dopasowanych wierszy ERA5 — sprawdź kody stacji i czas UTC")
    return out


def folds(pool, frame, origins, end):
    """(origin, trening, test): trening to wiersze puli sprzed origin − 24 h; test to godziny kwartału z pm25_lag24.

    Warunek pm25_lag24 daje wszystkim modelom i persystencji te same wiersze testowe.
    """
    bounds = [*origins, end]
    for start, stop in zip(bounds, bounds[1:]):
        train = pool.filter(pl.col(delta.TIME) < start - HORIZON)
        test = frame.filter(
            pl.col(delta.TIME).is_between(start, stop, closed="left") & pl.col("pm25_lag24").is_not_null()
        )
        yield start, train, test


def fit(recipe, train, seed=modeling.DEFAULT_SEED):
    kind, features, params, stages = recipe
    if kind == "ratio":
        return modeling.train_ratio_model(train, features, weight_power=1.0, params=params, seed=seed, stages=stages)
    return modeling.train_level_model(train, features, params=params, seed=seed, stages=stages)


def predict(model, frame, features):
    if model.kind_ == "ratio":
        return modeling.predict_level(model, frame, features)
    return modeling.predict_direct(model, frame, features)


def baselines(pool, frame, origins, end):
    """Prognozy punktów odniesienia: średnia z treningu, persystencja 24 h, zerowa zmiana (średnia z ostatniej doby)."""
    parts = []
    for origin, train, test in folds(pool, frame, origins, end):
        parts.append(test.select(*KEY, TARGET).with_columns(
            pl.lit(float(train[TARGET].mean())).alias("Dummy (średnia z treningu)"),
            test["pm25_lag24"].alias("Persystencja 24 h"),
            test[delta.BASE].alias("Zerowa zmiana (średnia z ostatniej doby)"),
            pl.lit(origin).alias("origin"),
        ))
    return pl.concat(parts)


def rolling_origin(name, recipe, pool, frame, origins, end, dataset_id, seed=modeling.DEFAULT_SEED):
    """Prognozy modelu dla każdego originu; modele trafiają do cache (klucz: zbiór, origin, przepis, ziarno)."""
    kind, features, params, stages = recipe
    parts = []
    for origin, train, test in folds(pool, frame, origins, end):
        key = {"zbior": dataset_id, "origin": origin, "rodzaj": kind, "cechy": features,
               "hiperparametry": params, "etapy": stages, "ziarno": seed}
        model, _ = cache.cached(f"chrono-{name}", key, lambda: fit(recipe, train, seed))
        parts.append(test.select(*KEY, TARGET).with_columns(
            pl.Series("pred", predict(model, test, features)),
            pl.lit(origin).alias("origin"),
            pl.lit(train.height).alias("n_train"),
        ))
    return pl.concat(parts)
