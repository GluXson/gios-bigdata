"""Progi alarmów dobierane na prognozach poza próbą z całego zbioru treningowego.

Jedna walidacja (kilka bloków czasowych) ma niewiele niezależnych epizodów smogowych, więc próg
dobrany na niej nie przenosi się na test. Tu cały trening dzielimy na bloki czasowe warstwowane po
kwartałach, przypisane do kilku grup. Dla każdej grupy uczymy model na pozostałych blokach (z embargo
po bloku trzymanym) i przewidujemy blok trzymany. Połączone prognozy poza próbą obejmują każdy wiersz
treningu dokładnie raz i dają znacznie więcej epizodów do wyboru progu.
"""
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

try:
    from . import delta_features as delta
    from . import gold_features as gold
    from . import model_pm25 as modeling
except ImportError:
    import delta_features as delta
    import gold_features as gold
    import model_pm25 as modeling


def blocked_folds(frame, folds=5, block_hours=14 * 24, embargo_hours=delta.MAX_PM25_WINDOW, seed=modeling.DEFAULT_SEED):
    """Lista par (maska uczenia, maska bloku trzymanego); każdy wiersz jest trzymany w dokładnie jednej grupie."""
    hours = delta.epoch_hours(frame)
    block = (hours - hours.min()) // block_hours
    ids = np.unique(block)
    first = np.array([hours[block == i].min() for i in ids])
    group = (modeling.month_of(first) - 1) // 3
    rng = np.random.default_rng(seed)
    assignment = {}
    for g in np.unique(group):
        for position, block_id in enumerate(rng.permutation(ids[group == g])):
            assignment[int(block_id)] = position % folds
    fold = np.array([assignment[int(b)] for b in block])
    splits = []
    for k in range(folds):
        held = fold == k
        if not held.any():
            continue
        held_hours = np.unique(hours[held])
        nearest = np.searchsorted(held_hours, hours, side="left") - 1
        gap = hours - held_hours[np.clip(nearest, 0, None)]
        embargo = (nearest >= 0) & (gap > 0) & (gap <= embargo_hours) & ~held
        splits.append((~held & ~embargo, held))
    return splits


def cycle_trees(model):
    """Liczba drzew po ostatnim cyklu z poprawą, czyli rozmiar modelu bez dotrenowania."""
    history = model.history_.filter((pl.col("etap") == "cykl") & (pl.col("decyzja") == "poprawa"))
    return int(history["drzewa"][-1])


def _fit_fixed(frame, features, kind, weight_power, params, trees, rate, quantile, seed, base=delta.BASE):
    settings = {**modeling.PARAMS, **(params or {})}
    settings.pop("max_iter", None)
    settings.pop("learning_rate", None)
    if quantile:
        settings.update(loss="quantile", quantile=quantile)
    model = HistGradientBoostingRegressor(random_state=seed, max_iter=trees, learning_rate=rate, **settings)
    if kind == "ratio":
        scale = np.maximum(frame[base].to_numpy().astype(float), delta.MIN_BASE)
        model.fit(frame.select(features), frame[gold.TARGET].to_numpy().astype(float) / scale,
                  sample_weight=modeling.weights(scale, weight_power))
        model.base_ = base
    else:
        model.fit(frame.select(features), frame[gold.TARGET].to_numpy().astype(float))
    return model


def oof_level_predictions(train, features, kind, trees, weight_power=1.0, quantile=None, params=None,
                          rate=None, folds=5, block_hours=14 * 24, seed=modeling.DEFAULT_SEED, base=delta.BASE):
    """Prognozy poziomu PM2.5 poza próbą dla każdego wiersza treningu (model o stałej liczbie drzew na grupę)."""
    features = modeling.check_features(features, train.columns)
    rate = modeling.PARAMS["learning_rate"] if rate is None else rate
    predictions = np.full(train.height, np.nan)
    for fit_mask, held_mask in blocked_folds(train, folds, block_hours, seed=seed):
        model = _fit_fixed(train.filter(pl.Series(fit_mask)), features, kind, weight_power, params,
                           trees, rate, quantile, seed, base)
        part = train.filter(pl.Series(held_mask))
        predict = modeling.predict_level if kind == "ratio" else modeling.predict_direct
        predictions[held_mask] = predict(model, part, features)
    return predictions


def threshold_table(level_true, score, level=35.0, recalls=(0.7, 0.8, 0.9)):
    """Progi alarmu dla zadanych recalli wraz z oczekiwaną precyzją, liczone na prognozach poza próbą."""
    level_true = np.asarray(level_true, dtype=float)
    score = np.asarray(score, dtype=float)
    finite = np.isfinite(score)
    rows = []
    for recall in recalls:
        threshold = modeling.alert_threshold(level_true[finite], score[finite], level, recall)
        rows.append({
            "cel_recall": recall,
            "prog_dokladny": threshold,
            **modeling.alarm_metrics(level_true[finite], score[finite], threshold, level),
        })
    return rows


def precision_recall_curve(level_true, score, level=35.0, thresholds=None):
    """Recall i precyzja alarmu dla siatki progów."""
    level_true = np.asarray(level_true, dtype=float)
    score = np.asarray(score, dtype=float)
    thresholds = np.linspace(10.0, 90.0, 81) if thresholds is None else thresholds
    return [modeling.alarm_metrics(level_true, score, t, level) for t in thresholds]
