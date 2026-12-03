"""Model PM2.5, horyzont 24 h: wieloetapowe uczenie, pora roku, selekcja cech, kalibracja i model alarmowy.

Model może przewidywać stosunek PM2.5(t) do średniej z ostatniej znanej doby d1 (poziom = d1 * stosunek)
albo wprost poziom. Każdy model przechodzi ten sam proces na zbiorze treningowym:

1. cykle: model rośnie o kolejne porcje drzew (warm start), po każdej porcji jest oceniany na walidacji;
   uczenie kończy się, gdy kolejne cykle nie poprawiają kryterium o min_gain (cierpliwość patience);
2. weryfikacja: dla najlepszego modelu liczymy niedoszacowanie w przedziałach stężeń;
3. dotrenowanie: przedziały z niedoszacowaniem dostają większe wagi, a model rośnie o kolejne drzewa
   z mniejszym learning_rate; zmiana jest przyjmowana tylko, gdy poprawia kryterium walidacji;
4. kalibracja: regresja izotoniczna poziomu przewidzianego na rzeczywisty, przyjmowana tylko wtedy, gdy
   poprawia RMSE w walidacji krzyżowej po blokach czasowych;
5. opcjonalny refit na pełnym treningu bez zmiany liczby drzew (wyłącza kalibrację).

Pora roku wchodzi na trzy sposoby: jako cechy (miesiąc, dzień roku, sezon grzewczy, pora roku),
jako walidacja warstwowana po kwartałach (każdy sezon jest w walidacji) oraz jako opcjonalny osobny
model dla sezonu grzewczego i poza nim. Cechy sezonowe są chronione przed selekcją cech.

Walidacja to bloki czasowe wycięte z treningu z embargo po każdym bloku, więc zbiór testowy
nie bierze udziału w żadnej decyzji.
"""
import copy
import time
import warnings
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

try:
    from . import delta_features as delta
    from . import gold_features as gold
except ImportError:
    import delta_features as delta
    import gold_features as gold


DEFAULT_SEED = gold.DEFAULT_SEED

PARAMS = dict(
    learning_rate=0.03, max_leaf_nodes=127, min_samples_leaf=100, l2_regularization=1.0,
    max_features=1.0, loss="squared_error", early_stopping=False, categorical_features="from_dtype",
)

STAGES = {
    "learning_rate": None,
    "trees_per_cycle": 150,
    "max_cycles": 10,
    "patience": 2,
    "min_gain": 0.001,
    "criterion": "RMSE_val",
    "quantile": None,
    "refine_rounds": 3,
    "refine_trees": 100,
    "refine_lr_factor": 0.5,
    "refine_boost": 3.0,
    "refine_min_shortfall": 0.05,
    "refine_min_rows": 20,
    "calibrate": True,
    "calibration_min_gain": 0.001,
    "val_share": 0.15,
    "val_block_hours": 14 * 24,
    "embargo_hours": delta.MAX_PM25_WINDOW,
    "refit_full": False,
}
QUICK_STAGES = {
    **STAGES, "learning_rate": 0.08, "trees_per_cycle": 100, "max_cycles": 5,
    "refine_rounds": 1, "refine_trees": 60,
}
FINAL_STAGES = dict(STAGES)
REFIT_STAGES = {**STAGES, "refit_full": True, "calibrate": False}
TUNE_STAGES = {**QUICK_STAGES, "max_cycles": 10, "refine_rounds": 0, "calibrate": False}
TUNED = ("max_leaf_nodes", "min_samples_leaf", "l2_regularization")
PARAM_GRID = [
    {"max_leaf_nodes": 127, "min_samples_leaf": 100},
    {"max_leaf_nodes": 63, "min_samples_leaf": 100},
    {"max_leaf_nodes": 255, "min_samples_leaf": 100},
    {"max_leaf_nodes": 127, "min_samples_leaf": 50},
    {"max_leaf_nodes": 127, "min_samples_leaf": 300},
]

BIN_EDGES = (15.0, 35.0, 75.0)
PM25_BIN_ORDER = ["<15", "15-35", "35-75", ">75"]
CHANGE_ORDER = ["spadek >30%", "spadek 10-30%", "bez zmiany (±10%)", "wzrost 10-30%", "wzrost >30%"]
FORBIDDEN = set(gold.EXCLUDED_COLUMNS) | {delta.RATIO}
STATION_KEY = delta.STATION
CRITERIA = ("RMSE_val", "pinball_val")
PROTECTED = (delta.BASE, *delta.SEASON, "miesiac", "miesiac_sin", "miesiac_cos", "stopniodni_grzania")


@dataclass
class Task:
    """Dane jednego uczenia: część treningowa, walidacyjna i opcjonalnie pełny zbiór do refitu."""
    x_fit: object
    y_fit: np.ndarray
    level_fit: np.ndarray
    weights_fit: object
    x_val: object
    level_val: np.ndarray
    scale_val: np.ndarray
    fold_val: np.ndarray = None
    x_all: object = None
    y_all: np.ndarray = None
    level_all: np.ndarray = None
    weights_all: object = None


def resolve_stages(stages=None):
    merged = {**STAGES, **(stages or {})}
    unknown = set(merged) - set(STAGES)
    if unknown:
        raise ValueError(f"Nieznane parametry etapów: {sorted(unknown)}")
    for name in ("trees_per_cycle", "max_cycles", "patience", "refine_trees"):
        if int(merged[name]) < 1:
            raise ValueError(f"{name} musi być >= 1")
    if not 0.0 < merged["val_share"] < 1.0:
        raise ValueError("val_share musi leżeć w przedziale (0, 1)")
    if merged["criterion"] not in CRITERIA:
        raise ValueError(f"criterion musi należeć do {CRITERIA}")
    if merged["criterion"] == "pinball_val" and not merged["quantile"]:
        raise ValueError("criterion pinball_val wymaga ustawionego quantile")
    return merged


def regression_metrics(y_true, y_pred, name, n_features):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true i y_pred muszą mieć równą, niezerową długość")
    if np.isnan(y_true).any() or np.isnan(y_pred).any():
        raise ValueError("y_true i y_pred nie mogą zawierać NaN")
    return {
        "model": name,
        "cechy": int(n_features),
        "n_test": int(len(y_true)),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def change_metrics(ratio_true, ratio_pred):
    """Błąd samej zmiany w punktach procentowych i trafność kierunku, gdy zmiana przekracza 10%."""
    ratio_true = np.asarray(ratio_true, dtype=float)
    ratio_pred = np.asarray(ratio_pred, dtype=float)
    moving = np.abs(ratio_true - 1.0) > 0.10
    direction = np.sign(ratio_pred[moving] - 1.0) == np.sign(ratio_true[moving] - 1.0)
    return {
        "MAE_zmiany_pp": round(float(np.mean(np.abs(ratio_pred - ratio_true))) * 100, 2),
        "kierunek_proc": round(float(direction.mean()) * 100, 1) if moving.any() else None,
    }


def evaluate_naive_baselines(train, test):
    """Średnia z train i persystencja 24 h; działa też na ramkach warstwy Gold (bez kolumn zbioru delta)."""
    y = test[gold.TARGET].to_numpy().astype(float)
    rows = [regression_metrics(y, np.full(len(y), float(train[gold.TARGET].mean())), "Dummy (średnia z train)", 0)]
    lag24 = test["pm25_lag24"].to_numpy().astype(float)
    valid = ~np.isnan(lag24)
    if not valid.any():
        raise ValueError("Brak niepustych wartości pm25_lag24")
    rows.append(regression_metrics(y[valid], lag24[valid], "Persystencja 24 h (pm25_lag24)", 1))
    return rows


def evaluate_naive(train, test):
    """Punkty odniesienia na tych samych wierszach testowych."""
    y = test[gold.TARGET].to_numpy().astype(float)
    base = test[delta.BASE].to_numpy().astype(float)
    rows = evaluate_naive_baselines(train, test)
    rows.append(regression_metrics(y, base, "Zerowa zmiana (średnia z ostatniej doby)", 1))
    rows.append(regression_metrics(y, base * float(train[delta.RATIO].mean()), "Średni stosunek z train × ostatnia doba", 1))
    return rows


def check_features(features, columns):
    features = list(features)
    leaked = set(features) & FORBIDDEN
    if leaked:
        raise ValueError(f"Wykryto niedozwolone cechy wycieku: {sorted(leaked)}")
    missing = [c for c in features if c not in columns]
    if missing:
        raise ValueError(f"Brak kolumn: {missing}")
    return features


def weights(base, power):
    """Wagi d1^p znormalizowane do średniej 1; p = 0 oznacza brak wag."""
    if not power:
        return None
    w = np.asarray(base, dtype=float) ** power
    return w / w.mean()


def balance_weights(level, alpha):
    """Wagi wyrównujące przedziały PM2.5 celu: alpha = 0 bez zmian, alpha = 1 każdy przedział waży łącznie tyle samo."""
    if not alpha:
        return None
    if not 0.0 < alpha <= 1.0:
        raise ValueError("balance musi leżeć w przedziale [0, 1]")
    bins = bin_index(level)
    counts = np.bincount(bins, minlength=len(BIN_EDGES) + 1).astype(float)
    w = counts[bins] ** -alpha
    return w / w.mean()


def _combine(first, second):
    if first is None or second is None:
        return second if first is None else first
    w = np.asarray(first) * np.asarray(second)
    return w / w.mean()


def bin_index(level):
    return np.digitize(np.asarray(level, dtype=float), BIN_EDGES)


def month_of(hours):
    """Miesiąc kalendarzowy (1-12) dla godzin liczonych od epoki."""
    months = np.asarray(hours, dtype="int64").astype("datetime64[h]").astype("datetime64[M]").astype("int64")
    return months % 12 + 1


def validation_split(frame, stages=None, seed=DEFAULT_SEED):
    """Dzieli trening na część uczącą i walidacyjną blokami czasowymi, warstwowo po kwartałach, z embargo po blokach."""
    stages = resolve_stages(stages)
    hours = delta.epoch_hours(frame)
    block = (hours - hours.min()) // stages["val_block_hours"]
    ids = np.unique(block)
    first = np.array([hours[block == i].min() for i in ids])
    group = (month_of(first) - 1) // 3
    rng = np.random.default_rng(seed)
    chosen = []
    for g in np.unique(group):
        pool = ids[group == g]
        if len(pool) < 2:
            continue
        count = min(max(1, round(len(pool) * stages["val_share"])), len(pool) - 1)
        chosen.extend(rng.choice(pool, size=count, replace=False).tolist())
    if not chosen:
        raise ValueError("Za mało bloków czasowych na wydzielenie walidacji")
    is_val = np.isin(block, chosen)
    val_hours = np.unique(hours[is_val])
    nearest = np.searchsorted(val_hours, hours, side="left") - 1
    gap = hours - val_hours[np.clip(nearest, 0, None)]
    embargo = (nearest >= 0) & (gap > 0) & (gap <= stages["embargo_hours"]) & ~is_val
    keep = ~is_val & ~embargo
    if not keep.any():
        raise ValueError("Po embargo brak danych do uczenia")
    return frame.filter(pl.Series(keep)), frame.filter(pl.Series(is_val)), int(embargo.sum())


def _round(value):
    return None if value is None else round(float(value), 4)


def _scores(level_true, level_pred, quantile=None):
    error = level_pred - level_true
    high = level_true >= BIN_EDGES[1]
    scores = {
        "MAE_val": float(np.mean(np.abs(error))),
        "RMSE_val": float(np.sqrt(np.mean(error ** 2))),
        "R2_val": float(r2_score(level_true, level_pred)),
        "bias_35plus": float(error[high].mean()) if high.any() else None,
        "pinball_val": None,
    }
    if quantile:
        miss = level_true - level_pred
        scores["pinball_val"] = float(np.mean(np.maximum(quantile * miss, (quantile - 1.0) * miss)))
    return scores


def _shortfalls(level_true, level_pred, stages):
    """Względne niedoszacowanie (0..1) w każdym przedziale stężeń; 0, gdy model nie zaniża lub brak danych."""
    bins = bin_index(level_true)
    result = np.zeros(len(BIN_EDGES) + 1)
    for b in range(len(result)):
        mask = bins == b
        if mask.sum() < stages["refine_min_rows"]:
            continue
        gap = float(np.mean(level_true[mask] - level_pred[mask]))
        result[b] = max(gap, 0.0) / max(float(level_true[mask].mean()), 1.0)
    return result


def _isotonic(x, y):
    return IsotonicRegression(y_min=0.0, out_of_bounds="clip").fit(x, y)


def _fit_calibrator(task, pred, stages):
    """Kalibracja izotoniczna oceniana krzyżowo po blokach: uczymy na jednej połowie, liczymy RMSE na drugiej."""
    folds = task.fold_val
    if folds is None:
        return None, "pominięto: brak podziału walidacji na bloki", None
    halves = [folds == 0, folds == 1]
    if min(int(h.sum()) for h in halves) < 50:
        return None, "pominięto: za mało danych walidacyjnych", None
    crossed = np.empty_like(pred)
    for i in (0, 1):
        crossed[halves[i]] = _isotonic(pred[halves[1 - i]], task.level_val[halves[1 - i]]).predict(pred[halves[i]])
    raw = _scores(task.level_val, pred)
    calibrated = _scores(task.level_val, crossed)
    text = f"RMSE {raw['RMSE_val']:.3f} -> {calibrated['RMSE_val']:.3f}"
    if calibrated["RMSE_val"] < raw["RMSE_val"] * (1.0 - stages["calibration_min_gain"]):
        return _isotonic(pred, task.level_val), "przyjęto: " + text, calibrated
    return None, "odrzucono: " + text, None


def fit_staged(task, params=None, stages=None, seed=DEFAULT_SEED):
    """Uczy model w etapach (cykle, weryfikacja, dotrenowanie, kalibracja, refit); zwraca model z historią."""
    stages = resolve_stages(stages)
    key = stages["criterion"]
    quantile = stages["quantile"]
    params = {**PARAMS, **(params or {})}
    params.pop("max_iter", None)
    if stages["learning_rate"] is not None:
        params["learning_rate"] = stages["learning_rate"]
    rate = params.pop("learning_rate")
    step = int(stages["trees_per_cycle"])
    started = time.perf_counter()
    history = []

    def record(stage, number, model, scores, decision):
        scores = scores or {}
        history.append({
            "etap": stage, "krok": number, "drzewa": int(model.n_iter_),
            "learning_rate": round(float(model.learning_rate), 5),
            "MAE_val": _round(scores.get("MAE_val")), "RMSE_val": _round(scores.get("RMSE_val")),
            "R2_val": _round(scores.get("R2_val")), "bias_35plus": _round(scores.get("bias_35plus")),
            "pinball_val": _round(scores.get("pinball_val")),
            "decyzja": decision, "czas_s": round(time.perf_counter() - started, 1),
        })

    def evaluate(model):
        pred = np.clip(model.predict(task.x_val), 0.0, None) * task.scale_val
        return _scores(task.level_val, pred, quantile), pred

    def new_model(max_iter, learning_rate):
        return HistGradientBoostingRegressor(
            random_state=seed, warm_start=True, max_iter=max_iter, learning_rate=learning_rate, **params,
        )

    y_val = task.level_val / task.scale_val
    w_val = task.scale_val ** (1.0 if quantile else 2.0)
    w_val = w_val / w_val.mean()
    w_fit = np.ones(len(task.y_fit)) if task.weights_fit is None else task.weights_fit
    if quantile:
        miss = y_val - float(np.quantile(task.y_fit, quantile))
        base_loss = float(np.average(np.maximum(quantile * miss, (quantile - 1.0) * miss), weights=w_val))
    else:
        base_loss = 0.5 * float(np.average((y_val - np.average(task.y_fit, weights=w_fit)) ** 2, weights=w_val))
    model = new_model(step * stages["max_cycles"], rate)
    model.set_params(early_stopping=True, scoring="loss", n_iter_no_change=step,
                     tol=stages["min_gain"] * base_loss)
    model.fit(task.x_fit, task.y_fit, sample_weight=task.weights_fit,
              X_val=task.x_val, y_val=y_val, sample_weight_val=w_val)
    model.set_params(early_stopping=False)
    curve = -np.asarray(model.validation_score_) * float((task.scale_val ** (1.0 if quantile else 2.0)).mean())
    curve = curve if quantile else np.sqrt(2.0 * curve)
    best_iter = int(np.argmin(curve))
    best_scores, best_pred = evaluate(model)
    for number, trees in enumerate(sorted({*range(step, int(model.n_iter_) + 1, step), int(model.n_iter_)}), 1):
        history.append({
            "etap": "cykl", "krok": number, "drzewa": trees, "learning_rate": round(float(rate), 5),
            "MAE_val": None, "RMSE_val": None if quantile else _round(curve[trees]), "R2_val": None,
            "bias_35plus": None, "pinball_val": _round(curve[trees]) if quantile else None,
            "decyzja": "poprawa" if trees <= best_iter or trees == step else "bez poprawy",
            "czas_s": round(time.perf_counter() - started, 1),
        })
    base_trees = int(model.n_iter_)

    multipliers = np.ones(len(BIN_EDGES) + 1)
    fit_weights = task.weights_fit
    fit_bins = bin_index(task.level_fit)
    accepted = 0
    for number in range(1, stages["refine_rounds"] + 1):
        short = _shortfalls(task.level_val, best_pred, stages)
        record("weryfikacja", number, model, best_scores,
               "niedoszacowanie wg przedziałów " + str(np.round(short, 3).tolist()))
        if short.max() < stages["refine_min_shortfall"]:
            record("dotrenowanie", number, model, best_scores, "pominięto: brak istotnego niedoszacowania")
            break
        boost = 1.0 + stages["refine_boost"] * short
        trial_weights = (np.ones(len(task.y_fit)) if fit_weights is None else fit_weights) * boost[fit_bins]
        trial_weights = trial_weights / trial_weights.mean()
        trial = copy.deepcopy(model)
        trial.set_params(learning_rate=rate * stages["refine_lr_factor"],
                         max_iter=int(trial.n_iter_) + int(stages["refine_trees"]))
        trial.fit(task.x_fit, task.y_fit, sample_weight=trial_weights)
        scores, pred = evaluate(trial)
        if scores[key] < best_scores[key]:
            model, best_scores, best_pred, fit_weights = trial, scores, pred, trial_weights
            multipliers = multipliers * boost
            accepted += 1
            record("dotrenowanie", number, trial, scores, "przyjęto")
        else:
            record("dotrenowanie", number, trial, scores, "odrzucono, zostaje poprzedni model")
            break

    calibrator = None
    if stages["calibrate"] and not stages["refit_full"] and not quantile:
        calibrator, decision, calibrated = _fit_calibrator(task, best_pred, stages)
        if calibrator is not None:
            best_scores = calibrated
        record("kalibracja", 1, model, best_scores, decision)

    validation_pred = best_pred
    if stages["refit_full"] and task.x_all is not None:
        total_trees = int(model.n_iter_)
        final = new_model(base_trees, rate)
        final.fit(task.x_all, task.y_all, sample_weight=task.weights_all)
        if accepted:
            all_weights = (np.ones(len(task.y_all)) if task.weights_all is None else task.weights_all)
            all_weights = all_weights * multipliers[bin_index(task.level_all)]
            final.set_params(learning_rate=rate * stages["refine_lr_factor"], max_iter=total_trees)
            final.fit(task.x_all, task.y_all, sample_weight=all_weights / all_weights.mean())
        model = final
        validation_pred = None
        record("refit", 1, model, None, "ponowne uczenie na pełnym treningu z tą samą liczbą drzew")

    model.history_ = pl.DataFrame(history, infer_schema_length=None)
    model.validation_rmse_ = best_scores["RMSE_val"]
    model.validation_score_ = best_scores[key]
    model.calibrator_ = calibrator
    model.val_level_true_ = task.level_val
    model.val_level_pred_ = validation_pred
    return model


def _task(train, features, kind, weight_power, stages, seed, base=delta.BASE, balance=0.0):
    stages = resolve_stages(stages)
    features = check_features(features, train.columns)
    if base not in delta.BASES:
        raise ValueError(f"base musi należeć do {delta.BASES}")
    fit, val, purged = validation_split(train, stages, seed)

    def pack(frame):
        level = frame[gold.TARGET].to_numpy().astype(float)
        if kind == "ratio":
            scale = np.maximum(frame[base].to_numpy().astype(float), delta.MIN_BASE)
            return frame.select(features), level / scale, level, scale, weights(scale, weight_power)
        return frame.select(features), level, level, np.ones(frame.height), None

    x_fit, y_fit, level_fit, _, w_fit = pack(fit)
    w_fit = _combine(w_fit, balance_weights(level_fit, balance))
    x_val, _, level_val, scale_val, _ = pack(val)
    val_hours = delta.epoch_hours(val)
    block = (val_hours - val_hours.min()) // stages["val_block_hours"]
    fold = np.searchsorted(np.unique(block), block) % 2
    task = Task(x_fit=x_fit, y_fit=y_fit, level_fit=level_fit, weights_fit=w_fit,
                x_val=x_val, level_val=level_val, scale_val=scale_val, fold_val=fold)
    if stages["refit_full"]:
        task.x_all, task.y_all, task.level_all, _, task.weights_all = pack(train)
        task.weights_all = _combine(task.weights_all, balance_weights(task.level_all, balance))
    return task, stages, {"fit": fit.height, "val": val.height, "embargo": purged}


def _train(train, features, kind, weight_power, params, stages, seed, base=delta.BASE, balance=0.0):
    if balance:
        stages = {**(stages or {}), "calibrate": False}
    task, stages, rows = _task(train, features, kind, weight_power, stages, seed, base, balance)
    model = fit_staged(task, params, stages, seed)
    model.split_rows_ = rows
    model.base_ = base
    model.balance_ = balance
    model.kind_ = kind
    return model


def train_ratio_model(train, features, weight_power=2.0, params=None, seed=DEFAULT_SEED, stages=None,
                      base=delta.BASE, balance=0.0):
    """Model stosunku PM2.5(t)/baza uczony z wagą baza^p (p = 2 daje błąd kwadratowy w ug/m3).

    base: delta.BASE (ostatnia doba d1) albo delta.BASE_3D (średnia z trzech dób).
    balance: 0 bez zmian, 1 każdy przedział PM2.5 celu waży w uczeniu łącznie tyle samo. Przy balance > 0
    kalibracja jest wyłączona: izotoniczna kalibracja na walidacji o naturalnym rozkładzie cofnęłaby wyrównanie.
    """
    return _train(train, features, "ratio", weight_power, params, stages, seed, base, balance)


def train_level_model(train, features, params=None, seed=DEFAULT_SEED, stages=None, balance=0.0):
    """Model bezpośrednio na poziomie PM2.5, ten sam proces uczenia co model stosunku."""
    return _train(train, features, "level", 0.0, params, stages, seed, balance=balance)


def train_quantile_model(train, features, quantile=0.8, weight_power=1.0, params=None, seed=DEFAULT_SEED, stages=None,
                         base=delta.BASE):
    """Model kwantylowy poziomu PM2.5 (stosunek z wagą d1 daje dokładnie stratę pinball w ug/m3)."""
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile musi leżeć w przedziale (0, 1)")
    stages = {**(stages or {}), "criterion": "pinball_val", "quantile": quantile, "refine_rounds": 0, "calibrate": False}
    params = {**(params or {}), "loss": "quantile", "quantile": quantile}
    return _train(train, features, "ratio", weight_power, params, stages, seed, base)


def _calibrated(model, level):
    calibrator = getattr(model, "calibrator_", None)
    return level if calibrator is None else np.clip(calibrator.predict(level), 0.0, None)


def predict_ratio(model, frame, features):
    return np.clip(model.predict(frame.select(list(features))), 0.0, None)


def predict_level(model, frame, features):
    scale = np.maximum(frame[getattr(model, "base_", delta.BASE)].to_numpy().astype(float), delta.MIN_BASE)
    return _calibrated(model, predict_ratio(model, frame, features) * scale)


def tune_params(train, features, grid=PARAM_GRID, kind="ratio", weight_power=1.0, stages=TUNE_STAGES,
                seed=DEFAULT_SEED):
    """Porównuje zestawy hiperparametrów na walidacji blokowej z treningu (test nie bierze udziału).

    Każdy zestaw nadpisuje PARAMS; uczenie z early stopping, domyślnie szybkie (learning_rate 0,08).
    Zwraca tabelę posortowaną rosnąco wg RMSE walidacji; pierwszy wiersz to najlepszy zestaw.
    """
    if kind not in ("ratio", "level"):
        raise ValueError("kind musi być ratio albo level")
    rows = []
    for params in grid:
        unknown = set(params) - set(TUNED)
        if unknown:
            raise ValueError(f"Strojenie obejmuje tylko {TUNED}, nie {sorted(unknown)}")
        started = time.perf_counter()
        model = _train(train, features, kind, weight_power if kind == "ratio" else 0.0, params, stages, seed)
        rows.append({
            **{name: params.get(name, PARAMS[name]) for name in TUNED},
            "drzewa": int(model.n_iter_),
            "RMSE_val": round(float(model.validation_rmse_), 4),
            "czas_s": round(time.perf_counter() - started, 1),
        })
    table = pl.DataFrame(rows).sort("RMSE_val")
    current = table.filter(*[pl.col(name) == PARAMS[name] for name in TUNED])
    reference = current["RMSE_val"][0] if current.height else None
    return table.with_columns(
        (100.0 * (pl.col("RMSE_val") / reference - 1.0)).round(2).alias("zmiana_vs_obecne_proc")
        if reference else pl.lit(None, dtype=pl.Float64).alias("zmiana_vs_obecne_proc")
    )


def best_params(table):
    """Najlepszy zestaw z tabeli tune_params jako słownik do przekazania w params."""
    return {name: table[name][0] for name in TUNED}


def predict_direct(model, frame, features):
    return _calibrated(model, np.clip(model.predict(frame.select(list(features))), 0.0, None))


def train_seasonal_models(train, features, kind="level", weight_power=1.0, params=None, seed=DEFAULT_SEED, stages=None):
    """Osobny model dla sezonu grzewczego (październik-kwiecień) i dla pozostałych miesięcy."""
    mask = delta.heating_mask(train)
    models = {}
    for flag in (True, False):
        part = train.filter(pl.Series(mask == flag))
        models[flag] = _train(part, features, kind, weight_power if kind == "ratio" else 0.0, params, stages, seed)
    return models


def predict_seasonal(models, frame, features, kind="level"):
    mask = delta.heating_mask(frame)
    result = np.zeros(frame.height)
    for flag, model in models.items():
        selected = mask == flag
        if selected.any():
            part = frame.filter(pl.Series(selected))
            predict = predict_level if kind == "ratio" else predict_direct
            result[selected] = predict(model, part, features)
    return result


def training_summary(model):
    history = model.history_
    accepted = history.filter((pl.col("etap") == "dotrenowanie") & (pl.col("decyzja") == "przyjęto")).height
    return {
        "drzewa": int(model.n_iter_),
        "cykle": history.filter(pl.col("etap") == "cykl").height,
        "dotrenowania": accepted,
        "kalibracja": getattr(model, "calibrator_", None) is not None,
        "RMSE_val": round(float(model.validation_rmse_), 3),
    }


def alert_threshold(level_true, score, level=35.0, target_recall=0.8):
    """Próg prognozy, przy którym alarm wykrywa zadany odsetek epizodów (rzeczywiste PM2.5 > level)."""
    positive = np.asarray(level_true, dtype=float) > level
    if positive.sum() < 10:
        raise ValueError("Za mało epizodów w walidacji, by dobrać próg alarmu")
    return float(np.quantile(np.asarray(score, dtype=float)[positive], 1.0 - target_recall))


def alert_policy(model, level=35.0, target_recall=0.8):
    """Próg alarmu dobrany na walidacji modelu (nie na teście)."""
    if model.val_level_pred_ is None:
        raise ValueError("Model po refitcie nie ma prognoz walidacyjnych; użyj trybu bez refitu")
    return alert_threshold(model.val_level_true_, _calibrated(model, model.val_level_pred_), level, target_recall)


def alarm_metrics(level_true, score, threshold, level=35.0):
    actual = np.asarray(level_true, dtype=float) > level
    alarm = np.asarray(score, dtype=float) >= threshold
    hits = int((actual & alarm).sum())
    return {
        "prog": round(float(threshold), 1),
        "alarmy": int(alarm.sum()),
        "recall_proc": round(100.0 * hits / max(int(actual.sum()), 1), 1),
        "precyzja_proc": round(100.0 * hits / max(int(alarm.sum()), 1), 1),
    }


def quantile_coverage(level_true, level_pred):
    return round(float((np.asarray(level_true, dtype=float) <= np.asarray(level_pred, dtype=float)).mean() * 100), 1)


def weak_features(names, means, stds, protect=(), min_share=0.001, noise_factor=2.0):
    """Cechy, których ważność jest poniżej progu względnego lub nieodróżnialna od szumu permutacji."""
    top = max(means)
    return [
        name for name, mean, std in zip(names, means, stds)
        if name not in protect and mean < max(min_share * top, noise_factor * std)
    ]


def validation_importance(model, val, features, kind, sample=20000, repeats=3, seed=DEFAULT_SEED):
    """Ważność permutacyjna na próbce walidacyjnej, liczona jako wzrost MSE poziomu w ug/m3."""
    part = val.sample(n=min(sample, val.height), seed=seed)
    if kind == "ratio":
        target, sample_weight = part[delta.RATIO].to_numpy(), weights(part[delta.BASE].to_numpy(), 2.0)
    else:
        target, sample_weight = part[gold.TARGET].to_numpy(), None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = permutation_importance(
            model, part.select(list(features)), target, scoring="neg_mean_squared_error",
            sample_weight=sample_weight, n_repeats=repeats, random_state=seed, n_jobs=1,
        )
    return pl.DataFrame({
        "cecha": list(features), "waznosc": result.importances_mean, "std": result.importances_std,
    }).sort("waznosc", descending=True)


def select_features(train, features, kind="ratio", weight_power=1.0, params=None, stages=None,
                    seed=DEFAULT_SEED, protect=PROTECTED, rounds=3, tolerance=0.002,
                    min_share=0.001, noise_factor=2.0):
    """Iteracyjnie usuwa cechy bez wpływu na wynik; usunięcie zostaje, gdy RMSE walidacji rośnie o mniej niż tolerance.

    Cechy z listy protect (poziom bazowy, miesiąc, dzień roku, sezon grzewczy, pora roku) nie są usuwane.
    """
    prune = {**QUICK_STAGES, **(stages or {}), "refit_full": False, "calibrate": False, "refine_rounds": 0}
    _, val, _ = validation_split(train, prune, seed)
    current = list(features)
    model = _train(train, current, kind, weight_power, params, prune, seed)
    best_rmse = model.validation_rmse_
    start_rmse, report = best_rmse, []
    for number in range(1, rounds + 1):
        table = validation_importance(model, val, current, kind, seed=seed)
        weak = weak_features(table["cecha"].to_list(), table["waznosc"].to_list(), table["std"].to_list(),
                             protect, min_share, noise_factor)
        if not weak or len(weak) >= len(current):
            break
        candidate = [f for f in current if f not in weak]
        trial = _train(train, candidate, kind, weight_power, params, prune, seed)
        kept = trial.validation_rmse_ <= best_rmse * (1.0 + tolerance)
        decision = "usunięto" if kept else "usunięcie odrzucone (RMSE walidacji rośnie)"
        for row in table.filter(pl.col("cecha").is_in(weak)).iter_rows(named=True):
            report.append({"runda": number, **row, "RMSE_val_po": round(trial.validation_rmse_, 4), "decyzja": decision})
        if not kept:
            break
        current, model, best_rmse = candidate, trial, min(best_rmse, trial.validation_rmse_)
    summary = {"cechy_przed": len(features), "cechy_po": len(current),
               "RMSE_val_przed": round(start_rmse, 4), "RMSE_val_po": round(best_rmse, 4)}
    return current, pl.DataFrame(report, infer_schema_length=None), summary


def _summary(diag, by):
    total = diag.height
    return (
        diag.group_by(by)
        .agg(
            pl.len().alias("n"),
            pl.col(gold.TARGET).mean().alias("srednie_pm25"),
            pl.col("pred").mean().alias("srednia_pred"),
            pl.col("abs_err").mean().alias("MAE"),
            pl.col("bias").mean().alias("bias"),
        )
        .with_columns((100.0 * pl.col("n") / total).alias("udzial_proc"))
        .select(by, "n", "udzial_proc", "srednie_pm25", "srednia_pred", "MAE", "bias")
        .sort(by)
        .with_columns(pl.col(pl.Float64).round(2))
    )


def _bin_expr(column, labels):
    return (
        pl.when(column < BIN_EDGES[0]).then(pl.lit(labels[0]))
        .when(column < BIN_EDGES[1]).then(pl.lit(labels[1]))
        .when(column < BIN_EDGES[2]).then(pl.lit(labels[2]))
        .otherwise(pl.lit(labels[3])).cast(pl.Enum(labels))
    )


def diagnostics(test, y_pred, min_station_rows=500):
    """Błędy wg poziomu PM2.5, poziomu prognozy (kalibracja), zmiany, kwartału, sezonu grzewczego, typu stacji i stacji."""
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_pred) != test.height:
        raise ValueError("Długość y_pred musi odpowiadać liczbie wierszy test")
    target, ratio = pl.col(gold.TARGET), pl.col(delta.RATIO)
    diag = (
        test.select(
            STATION_KEY, "typ_stacji",
            pl.col(delta.TIME).dt.quarter().alias("kwartal"),
            pl.col(delta.TIME).dt.month().is_in(list(delta.HEATING_MONTHS)).alias("sezon_grzewczy"),
            gold.TARGET, delta.RATIO,
        )
        .with_columns(pl.Series("pred", y_pred))
        .with_columns(
            (pl.col("pred") - target).abs().alias("abs_err"),
            (pl.col("pred") - target).alias("bias"),
            _bin_expr(target, PM25_BIN_ORDER).alias("przedzial_pm25"),
            _bin_expr(pl.col("pred"), PM25_BIN_ORDER).alias("przedzial_pred"),
            pl.when(ratio < 0.7).then(pl.lit(CHANGE_ORDER[0]))
            .when(ratio < 0.9).then(pl.lit(CHANGE_ORDER[1]))
            .when(ratio <= 1.1).then(pl.lit(CHANGE_ORDER[2]))
            .when(ratio <= 1.3).then(pl.lit(CHANGE_ORDER[3]))
            .otherwise(pl.lit(CHANGE_ORDER[4])).cast(pl.Enum(CHANGE_ORDER)).alias("zmiana_rzeczywista"),
        )
    )
    by_station = _summary(diag, STATION_KEY).filter(pl.col("n") >= min_station_rows).sort("MAE", descending=True)
    return {
        "by_pm25_bin": _summary(diag, "przedzial_pm25"),
        "by_pred_bin": _summary(diag, "przedzial_pred"),
        "by_change": _summary(diag, "zmiana_rzeczywista"),
        "by_quarter": _summary(diag, "kwartal"),
        "by_heating": _summary(diag, "sezon_grzewczy"),
        "by_station_type": _summary(diag, "typ_stacji"),
        "by_station": by_station,
    }


def baseline_diagnostics(test, y_pred, min_station_rows=500):
    """Błędy wg poziomu PM2.5, kwartału, typu stacji i stacji dla ramek warstwy Gold (bez stosunku do d1).

    Używane przez notebooki eksperymentów na warstwie Gold; zbiór delta ma pełniejsze diagnostics().
    """
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_pred) != test.height:
        raise ValueError("Długość y_pred musi odpowiadać liczbie wierszy test")
    target = pl.col(gold.TARGET)
    diag = (
        test.select(STATION_KEY, "typ_stacji", pl.col(delta.TIME).dt.quarter().alias("kwartal"), gold.TARGET)
        .with_columns(pl.Series("pred", y_pred))
        .with_columns(
            (pl.col("pred") - target).abs().alias("abs_err"),
            (pl.col("pred") - target).alias("bias"),
            _bin_expr(target, PM25_BIN_ORDER).alias("przedzial_pm25"),
        )
    )
    stations = (
        diag.group_by(STATION_KEY, "typ_stacji")
        .agg(
            pl.len().alias("n"),
            target.mean().alias("srednie_pm25"),
            pl.col("pred").mean().alias("srednia_pred"),
            pl.col("abs_err").mean().alias("MAE"),
        )
        .filter(pl.col("n") >= min_station_rows)
        .sort("MAE", descending=True)
        .with_columns(pl.col(pl.Float64).round(2))
    )
    return {
        "by_pm25_bin": _summary(diag, "przedzial_pm25"),
        "by_quarter": _summary(diag, "kwartal"),
        "by_station_type": _summary(diag, "typ_stacji"),
        "stations": stations,
    }
