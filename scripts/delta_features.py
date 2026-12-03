"""Cechy zmian PM2.5 dla prognozy 24 h.

Prognoza w godzinie t jest robiona z wyprzedzeniem 24 h, więc ostatnia znana godzina to t-24.
Trzy ostatnie znane doby to okna: d1 = t-47..t-24, d2 = t-71..t-48, d3 = t-95..t-72.
Alternatywna baza zmiany pm25_3d to średnia z trzech dób t-95..t-24 (gdy brak połowy godzin, d1).
Model nie przewiduje poziomu, tylko stosunek PM2.5(t) do średniej z ostatniej doby (d1);
poziom odtwarzamy jako d1 * stosunek. Wszystkie okna PM2.5 kończą się na t-24.
Najdalsza użyta godzina historii to t-168 (pm25_lag168), czyli granica embargo podziału Gold.
Cechy sąsiednich stacji to średnia d1 z najbliższych stacji w tej samej godzinie t,
więc również nie sięgają bliżej niż t-24.
Cechy pory roku (dzień roku, sezon grzewczy, pora roku) zależą tylko od czasu docelowej godziny t.
Pogoda w godzinie t jest reanalizą, nie prognozą dostępną w chwili predykcji.
"""
import hashlib
import json
import math
import warnings
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import polars as pl

try:
    from . import gold_features as gold
    from .pipeline_config import GOLD_DIR, PERIOD, ROOT, SILVER_DIR
except ImportError:
    import gold_features as gold
    from pipeline_config import GOLD_DIR, PERIOD, ROOT, SILVER_DIR


SOURCE = SILVER_DIR / f"pm25_pogoda_{PERIOD}.parquet"
OUT_DIR = GOLD_DIR / "delta"

STATION = gold.KEY_COLUMNS[0]
TIME = gold.KEY_COLUMNS[1]
TARGET = gold.TARGET

HORIZON = 24
DAY = 24
LONG_LAG = 168
MIN_BASE = 1.0
CALM_KMH = 7.2
NEIGHBORS = 5
SAMPLE_SIZE = 500_000
SEED = gold.DEFAULT_SEED
MAX_PM25_WINDOW = max(3 * DAY + HORIZON - 1, LONG_LAG)
HEATING_MONTHS = (10, 11, 12, 1, 2, 3, 4)
SEASON_NAMES = ["zima", "wiosna", "lato", "jesien"]

BASE = "pm25_d1"
BASE_3D = "pm25_3d"
BASES = (BASE, BASE_3D)
RATIO = "cel_stosunek"
STATION_CODE = "stacja_kat"

HISTORY = [
    "pm25_d1", "pm25_d2", "pm25_d3", "pm25_max_d1", "zmiana_d1_d2", "zmiana_d2_d3",
    "pm25_lag24", "pm25_lag168", "lag24_do_d1", "lag168_do_d1",
]
NEIGHBOR = ["sasiedzi_pm25_d1", "sasiedzi_do_d1"]
STATION_ID = [STATION_CODE]
SEASON = ["dzien_roku_sin", "dzien_roku_cos", "sezon_grzewczy", "pora_roku"]
WEATHER_NOW = [
    "temperature_2m", "relative_humidity_2m", "precipitation", "surface_pressure", "wind_speed_10m",
    "wiatr_u", "wiatr_v", "cisnienie_zmiana3h", "temperatura_zmiana24h", "stopniodni_grzania",
    "opad_suma6h", "opad_suma24h",
]
WEATHER_DELTA = ["temp_vs_d1", "temp_vs_3d", "wiatr_vs_d1", "wiatr_vs_3d", "wilg_vs_d1", "cisnienie_vs_d1"]
STAGNATION = ["godziny_ciszy_24h", "wiatr_sr_12h", "temp_min_24h"]
CALENDAR_STATION = [
    "godzina", "dzien_tygodnia", "miesiac", "weekend", "swieto", "dzien_wolny",
    "godzina_sin", "godzina_cos", "miesiac_sin", "miesiac_cos",
    "typ_stacji", "typ_obszaru", "wysokosc_m", "siatka_szerokosc", "siatka_dlugosc",
]
NEW_FEATURES = HISTORY + NEIGHBOR + STATION_ID + SEASON + WEATHER_DELTA + STAGNATION
FEATURES_ALL = HISTORY + NEIGHBOR + STATION_ID + SEASON + CALENDAR_STATION + WEATHER_NOW + WEATHER_DELTA + STAGNATION

_missing = (set(WEATHER_NOW) | set(CALENDAR_STATION)) - set(gold.FEATURE_COLUMNS)
if _missing:
    raise ImportError(f"Cechy spoza warstwy silver/gold: {sorted(_missing)}")


class StaleDatasetError(ValueError):
    """Zapisany zbiór delta powstał z innej listy cech niż obecny kod."""


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _past_mean(column, window, shift=HORIZON):
    return pl.col(column).shift(shift).rolling_mean(window, min_samples=window // 2).over(STATION)


def neighbor_index(frame, count=NEIGHBORS):
    """Dla każdej stacji (kolejność alfabetyczna) indeksy najbliższych stacji wg współrzędnych siatki."""
    coords = frame.group_by(STATION).agg(
        pl.col("siatka_szerokosc").first(), pl.col("siatka_dlugosc").first(),
    ).sort(STATION)
    names = coords[STATION].to_list()
    lat = np.radians(coords["siatka_szerokosc"].to_numpy().astype(float))
    lon = np.radians(coords["siatka_dlugosc"].to_numpy().astype(float))
    dx = (lon[:, None] - lon[None, :]) * np.cos((lat[:, None] + lat[None, :]) / 2)
    dy = lat[:, None] - lat[None, :]
    distance = np.hypot(dx, dy) * 6371.0
    np.fill_diagonal(distance, np.inf)
    chosen = min(count, len(names) - 1)
    return names, np.argsort(distance, axis=1)[:, :chosen]


def add_neighbor_features(frame, column=BASE):
    """Średnia kolumny `column` (domyślnie d1) najbliższych stacji w tej samej godzinie t: kolumna sasiedzi_<column>."""
    output = f"sasiedzi_{column}"
    names, order = neighbor_index(frame)
    if order.shape[1] == 0:
        return frame.with_columns(pl.lit(None, dtype=pl.Float64).alias(output))
    wide = frame.select(TIME, STATION, column).pivot(on=STATION, index=TIME, values=column).sort(TIME)
    times = wide[TIME]
    matrix = wide.select(names).to_numpy().astype(float)
    means = np.full(matrix.shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(len(names)):
            means[:, i] = np.nanmean(matrix[:, order[i]], axis=1)
    station_dtype = frame.schema[STATION]
    parts = [
        pl.DataFrame({
            TIME: times,
            STATION: [name] * len(times),
            output: np.ascontiguousarray(means[:, i]),
        }).with_columns(pl.col(STATION).cast(station_dtype), pl.col(output).fill_nan(None))
        for i, name in enumerate(names)
    ]
    return frame.join(pl.concat(parts), on=[TIME, STATION], how="left", validate="1:1")


def season_expressions():
    month = pl.col(TIME).dt.month()
    angle = pl.col(TIME).dt.ordinal_day().cast(pl.Float64) * (2 * math.pi / 365.25)
    season = (
        pl.when(month.is_in([12, 1, 2])).then(pl.lit("zima"))
        .when(month.is_in([3, 4, 5])).then(pl.lit("wiosna"))
        .when(month.is_in([6, 7, 8])).then(pl.lit("lato"))
        .otherwise(pl.lit("jesien"))
    )
    return [
        angle.sin().alias("dzien_roku_sin"),
        angle.cos().alias("dzien_roku_cos"),
        month.is_in(list(HEATING_MONTHS)).alias("sezon_grzewczy"),
        season.cast(pl.Enum(SEASON_NAMES)).alias("pora_roku"),
    ]


def stagnation_expressions():
    """Godziny ciszy, średni wiatr i minimum temperatury w oknach pogody kończących się na t."""
    return [
        (pl.col("wind_speed_10m") <= CALM_KMH).cast(pl.Int16)
        .rolling_sum(DAY, min_samples=DAY).over(STATION).alias("godziny_ciszy_24h"),
        pl.col("wind_speed_10m").rolling_mean(12, min_samples=12).over(STATION).alias("wiatr_sr_12h"),
        pl.col("temperature_2m").rolling_min(DAY, min_samples=DAY).over(STATION).alias("temp_min_24h"),
    ]


def add_features(base):
    """Dodaje cechy historii (okna kończą się na t-24), sąsiadów, pory roku, zmian pogody, stagnacji i cel (stosunek)."""
    base = base.sort(STATION, TIME)
    stations = base[STATION].unique().sort().to_list()
    past = pl.col(TARGET).shift(HORIZON)
    staged = base.with_columns(
        _past_mean(TARGET, DAY).alias("pm25_d1"),
        _past_mean(TARGET, DAY, 2 * DAY).alias("pm25_d2"),
        _past_mean(TARGET, DAY, 3 * DAY).alias("pm25_d3"),
        _past_mean(TARGET, 3 * DAY).alias(BASE_3D),
        past.rolling_max(DAY, min_samples=DAY // 2).over(STATION).alias("pm25_max_d1"),
        past.over(STATION).alias("pm25_lag24"),
        pl.col(TARGET).shift(LONG_LAG).over(STATION).alias("pm25_lag168"),
        _past_mean("temperature_2m", DAY).alias("_temp_d1"),
        _past_mean("temperature_2m", 3 * DAY).alias("_temp_3d"),
        _past_mean("wind_speed_10m", DAY).alias("_wiatr_d1"),
        _past_mean("wind_speed_10m", 3 * DAY).alias("_wiatr_3d"),
        _past_mean("relative_humidity_2m", DAY).alias("_wilg_d1"),
        _past_mean("surface_pressure", DAY).alias("_cisnienie_d1"),
        *stagnation_expressions(),
    )
    staged = add_neighbor_features(staged)
    solid = pl.col("pm25_d1") >= MIN_BASE
    result = staged.with_columns(
        pl.when(pl.col("pm25_d2") >= MIN_BASE).then(pl.col("pm25_d1") / pl.col("pm25_d2") - 1.0).alias("zmiana_d1_d2"),
        pl.when(pl.col("pm25_d3") >= MIN_BASE).then(pl.col("pm25_d2") / pl.col("pm25_d3") - 1.0).alias("zmiana_d2_d3"),
        pl.when(solid).then(pl.col("pm25_lag24") / pl.col("pm25_d1")).alias("lag24_do_d1"),
        pl.when(solid).then(pl.col("pm25_lag168") / pl.col("pm25_d1")).alias("lag168_do_d1"),
        pl.when(solid).then(pl.col("sasiedzi_pm25_d1") / pl.col("pm25_d1")).alias("sasiedzi_do_d1"),
        pl.coalesce(BASE_3D, "pm25_d1").alias(BASE_3D),
        pl.col(STATION).cast(pl.Enum(stations)).alias(STATION_CODE),
        *season_expressions(),
        (pl.col("temperature_2m") - pl.col("_temp_d1")).alias("temp_vs_d1"),
        (pl.col("temperature_2m") - pl.col("_temp_3d")).alias("temp_vs_3d"),
        (pl.col("wind_speed_10m") - pl.col("_wiatr_d1")).alias("wiatr_vs_d1"),
        (pl.col("wind_speed_10m") - pl.col("_wiatr_3d")).alias("wiatr_vs_3d"),
        (pl.col("relative_humidity_2m") - pl.col("_wilg_d1")).alias("wilg_vs_d1"),
        (pl.col("surface_pressure") - pl.col("_cisnienie_d1")).alias("cisnienie_vs_d1"),
        pl.when(solid).then(pl.col(TARGET) / pl.col("pm25_d1")).alias(RATIO),
    )
    return result.drop([c for c in result.columns if c.startswith("_")]).sort(STATION, TIME)


def validate_grid(frame):
    """Okna liczone przesunięciami wierszy są poprawne tylko na pełnej, uporządkowanej siatce godzin."""
    if frame.is_empty() or any(frame[c].null_count() for c in gold.KEY_COLUMNS):
        raise ValueError("Pusta siatka lub NULL w kluczu stacja-czas")
    if frame.select(pl.struct(gold.KEY_COLUMNS).is_duplicated().any()).item():
        raise ValueError("Duplikat stacji i czasu UTC")
    per_station = frame.sort(gold.KEY_COLUMNS).group_by(STATION).agg(
        pl.len().alias("n"),
        pl.col(TIME).diff().drop_nulls().n_unique().alias("kroki"),
        pl.col(TIME).diff().drop_nulls().first().alias("krok"),
    )
    if per_station["n"].n_unique() != 1:
        raise ValueError("Stacje mają różne liczby godzin")
    steps = {d.total_seconds() for d in per_station["krok"].to_list()}
    if per_station["kroki"].max() > 1 or steps != {3600.0}:
        raise ValueError("Nieciągła lub nieposortowana siatka godzin UTC")


def build_frame(source=SOURCE):
    """Cechy na pełnej siatce silver; zostają wiersze z określonym stosunkiem (cel znany, baza >= MIN_BASE)."""
    columns = list(dict.fromkeys([*gold.KEY_COLUMNS, TARGET, *gold.FEATURE_COLUMNS]))
    base = pl.scan_parquet(source).select(columns).sort(gold.KEY_COLUMNS).collect()
    validate_grid(base)
    frame = add_features(base).filter(pl.col(RATIO).is_not_null())
    keep = list(dict.fromkeys([*gold.KEY_COLUMNS, TARGET, RATIO, BASE_3D, *NEW_FEATURES, *gold.FEATURE_COLUMNS]))
    return frame.select(keep).with_columns(
        pl.col("typ_stacji").cast(gold.STATION_TYPE_ENUM),
        pl.col("typ_obszaru").cast(gold.AREA_TYPE_ENUM),
    )


def epoch_hours(frame):
    return frame[TIME].dt.epoch("s").to_numpy() // 3600


def leak_check(train, test, max_hours=MAX_PM25_WINDOW):
    """Żadna godzina z okna historii wiersza treningowego (t-24..t-168) nie może należeć do testu."""
    train_h, test_h = epoch_hours(train), epoch_hours(test)
    if np.intersect1d(train_h, test_h).size:
        raise ValueError("Wspólne godziny między zbiorem treningowym i testowym")
    for h in range(HORIZON, max_hours + 1):
        if np.isin(train_h - h, test_h).any():
            raise ValueError(f"Cechy treningowe używają godzin testowych (okno t-{h})")


def split(sample, seed=SEED):
    return gold.split_quarterly_blocks(sample, seed=seed)


def build_dataset(source=SOURCE, out_dir=OUT_DIR, sample_size=SAMPLE_SIZE, seed=SEED):
    """Buduje, dzieli czasowo (bloki kwartalne + embargo 168 h) i zapisuje atomowo train/test/metadata."""
    source, out_dir = source.resolve(), out_dir.resolve()
    frame = build_frame(source)
    sample = frame.sample(n=min(sample_size, frame.height), seed=seed)
    train, test, info = split(sample, seed)
    if train.is_empty() or test.is_empty():
        raise ValueError("Pusty zbiór treningowy lub testowy")
    leak_check(train, test)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "horizon_hours": HORIZON, "min_base": MIN_BASE, "seed": seed, "neighbors": NEIGHBORS,
        "source": {"path": source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else source.as_posix(),
                   "size_bytes": source.stat().st_size, "sha256": _sha256_file(source)},
        "rows": {"frame": frame.height, "sampled": sample.height, "train": train.height, "test": test.height,
                 "embargo_purged": int(info["embargo_purged"])},
        "features": {"new": NEW_FEATURES, "all": FEATURES_ALL, "reference": list(gold.FEATURE_COLUMNS)},
        "stations": frame[STATION_CODE].dtype.categories.to_list(),
        "test_blocks": info["test_blocks"],
        "versions": {p: _package_version(p) for p in ("polars", "scikit-learn", "numpy")},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {n: out_dir / n for n in ("train.parquet", "test.parquet", "metadata.json")}
    temps = {n: p.with_name(p.name + ".part") for n, p in paths.items()}
    try:
        train.write_parquet(temps["train.parquet"], compression="snappy")
        test.write_parquet(temps["test.parquet"], compression="snappy")
        temps["metadata.json"].write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        for name in paths:
            temps[name].replace(paths[name])
    finally:
        for temp in temps.values():
            temp.unlink(missing_ok=True)
    return train, test, meta


def load_dataset(out_dir=OUT_DIR):
    out_dir = out_dir.resolve()
    paths = [out_dir / n for n in ("train.parquet", "test.parquet", "metadata.json")]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Brak {path}. Uruchom delta_features.build_dataset().")
    meta = json.loads(paths[2].read_text(encoding="utf-8"))
    if meta["features"]["all"] != FEATURES_ALL or meta["features"]["reference"] != list(gold.FEATURE_COLUMNS):
        raise StaleDatasetError("Zbiór delta jest zgodny ze starą listą cech. Zbuduj go ponownie.")
    if BASE_3D not in pl.scan_parquet(paths[0]).collect_schema().names():
        raise StaleDatasetError(f"Zbiór delta nie ma kolumny {BASE_3D}. Zbuduj go ponownie.")
    cast = [
        pl.col("typ_stacji").cast(gold.STATION_TYPE_ENUM),
        pl.col("typ_obszaru").cast(gold.AREA_TYPE_ENUM),
        pl.col(STATION_CODE).cast(pl.Enum(list(meta["stations"]))),
        pl.col("pora_roku").cast(pl.Enum(SEASON_NAMES)),
    ]
    train = pl.read_parquet(paths[0]).with_columns(cast)
    test = pl.read_parquet(paths[1]).with_columns(cast)
    if train.height != meta["rows"]["train"] or test.height != meta["rows"]["test"]:
        raise ValueError("Liczba wierszy nie zgadza się z metadata.json")
    leak_check(train, test)
    return train, test, meta


def get_dataset(rebuild=False):
    """Wczytuje zapisany zbiór; przy braku lub nieaktualnej liście cech buduje go od nowa."""
    if rebuild or not (OUT_DIR / "metadata.json").is_file():
        return build_dataset()
    try:
        return load_dataset()
    except StaleDatasetError:
        return build_dataset()


def main():
    train, test, meta = build_dataset()
    rows = meta["rows"]
    print(f"Ramka {rows['frame']:,}, próbka {rows['sampled']:,}, train {rows['train']:,}, test {rows['test']:,}, embargo -{rows['embargo_purged']:,}")
    print("Zapisano", OUT_DIR.relative_to(ROOT).as_posix())
    return train, test


if __name__ == "__main__":
    main()
