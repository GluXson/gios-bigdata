import json
import sys
from collections import deque
from datetime import datetime, timedelta
import time
import zipfile
from urllib.parse import urlsplit, parse_qsl


import polars as pl
import requests



try:
    from . import download_raw
    from .pipeline_config import RAW_DIR, YEARS, STATION_CODES, EXTRA_STATIONS
except ImportError:
    import download_raw
    from pipeline_config import RAW_DIR, YEARS, STATION_CODES, EXTRA_STATIONS


STACJE_XLSX = RAW_DIR / "stacje" / "metadane_stacji.xlsx"


HOURLY = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
]


ATTEMPTS = 3

# Dodatkowe zmienne dla eksperymentów ERA5 (notebook 13), pobierane osobno i jawnie z ERA5:
# boundary_layer_height nie istnieje w domyślnym best_match przed 2025.
# Ta sama liczba zmiennych co HOURLY, więc waga zapytania (WEIGHT_PER_YEAR) się zgadza.
ERA5_HOURLY = [
    "boundary_layer_height",
    "dew_point_2m",
    "cloud_cover",
    "shortwave_radiation",
    "pressure_msl",
    "wind_speed_100m",
]
ERA5_MODEL = "era5"
ERA5_DATASET = "openmeteo_era5"

WEIGHT_PER_YEAR = len(HOURLY) / 10 * 366 / 14

LIMITS = ((60, 500), (3600, 4500), (86400, 9000))

MAX_WAIT_SECONDS = 900
RETRY_STATUSES = (500, 502, 503, 504)



class RateLimited(RuntimeError):
    pass



class WeightLimiter:
    def __init__(self, limits=LIMITS):
        self.limits = limits
        self.events = deque()


    def _delay(self, weight, now):
        delay = 0.0

        for window, budget in self.limits:
            active = [(t, w) for t, w in self.events if now - t < window]
            need = sum(w for _, w in active) + weight - budget
            freed = 0.0

            for t, w in active:
                if need <= 0:
                    break

                freed += w

                if freed >= need:
                    delay = max(delay, t + window - now)
                    break

        return delay


    def wait(self, weight=WEIGHT_PER_YEAR):
        while True:
            now = time.monotonic()

            while self.events and now - self.events[0][0] >= self.limits[-1][0]:
                self.events.popleft()

            delay = self._delay(weight, now)

            if delay <= 0:
                break

            if delay > MAX_WAIT_SECONDS:
                raise RateLimited(
                    f"Limit Open-Meteo: wznów za ok. {delay / 60:.0f} min"
                )

            download_raw.logger.info("Limit Open-Meteo: czekam %.0f s", delay)
            time.sleep(delay + 0.5)

        self.events.append((time.monotonic(), weight))



def pm25_station_codes(year):
    with zipfile.ZipFile(RAW_DIR / str(year) / f"pomiary_{year}.zip") as archive:
        header = pl.read_excel(
            archive.read(f"{year}_PM25_1g.xlsx"),
            has_header=False,
            infer_schema_length=0,
        ).head(6)


    return sorted({STATION_CODES.get(code.strip(), code.strip()) for code in header.row(1)[1:]})



def station_coordinates(codes):
    stations = pl.read_excel(
        STACJE_XLSX,
        sheet_name="STACJE",
        infer_schema_length=0,
    )


    coordinates = (
        stations
        .filter(pl.col("Kod stacji").str.strip_chars().is_in(codes))
        .select(
            pl.col("Kod stacji").str.strip_chars().alias("kod_stacji"),
            pl.col("WGS84 φ N").cast(pl.Float64).alias("szerokosc"),
            pl.col("WGS84 λ E").cast(pl.Float64).alias("dlugosc"),
        )
        .unique("kod_stacji", keep="first", maintain_order=True)
        .sort("kod_stacji")
    )


    extra = pl.DataFrame(EXTRA_STATIONS).select("kod_stacji", "szerokosc", "dlugosc")
    coordinates = (
        pl.concat([coordinates, extra.filter(pl.col("kod_stacji").is_in(codes))])
        .unique("kod_stacji", keep="first")
        .sort("kod_stacji")
    )
    if coordinates.filter(~pl.col("szerokosc").is_between(-90, 90) | ~pl.col("dlugosc").is_between(-180, 180)).height:
        raise ValueError("Nieprawidłowe współrzędne stacji")
    missing = set(codes) - set(coordinates["kod_stacji"])


    if missing:
        raise ValueError(f"Brak współrzędnych dla stacji: {sorted(missing)}")


    return coordinates



def build_url(latitude, longitude, year, hourly=HOURLY, model=None):
    return (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={latitude}&longitude={longitude}"
        f"&start_date={year}-01-01&end_date={year}-12-31"
        f"&hourly={','.join(hourly)}"
        + (f"&models={model}" if model else "")
        + "&timezone=GMT"
    )



def weather_error(path, year, variables=HOURLY):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "plik nie jest poprawnym JSON-em"


    hourly = payload.get("hourly") if isinstance(payload, dict) else None


    if not isinstance(hourly, dict):
        return "brak sekcji 'hourly'"


    missing = [name for name in ["time", *variables] if name not in hourly]


    if missing:
        return f"brak zmiennych w 'hourly': {missing}"


    if any(not isinstance(hourly[name], list) for name in ["time", *variables]):
        return "zmienne hourly muszą być listami"


    lengths = {len(hourly[name]) for name in ["time", *variables]}


    if len(lengths) != 1 or 0 in lengths:
        return "puste albo nierównej długości listy w 'hourly'"


    start = datetime(year, 1, 1)
    hours = int((datetime(year + 1, 1, 1) - start).total_seconds() / 3600)
    expected = [(start + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(hours)]
    if hourly["time"] != expected:
        return f"niepełna lub nieuporządkowana siatka godzin {year}"
    return None



def download_weather_file(session, source, limiter):
    limiter.wait()

    try:
        return download_raw.import_source(session, source)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 429:
            raise RateLimited(
                "Open-Meteo zwróciło 429 (limit) — uruchom ponownie za kilka minut"
            ) from exc

        raise



def import_weather(session, source, limiter, hourly=HOURLY):
    target = RAW_DIR / source["dataset"] / source["filename"]
    metadata_path = target.with_name(target.name + ".metadata.json")


    if target.exists() and metadata_path.exists():
        previous_url = json.loads(metadata_path.read_text(encoding="utf-8"))["source_url"]
        def normalized_url(url):
            parts = urlsplit(url)
            params = dict(parse_qsl(parts.query))
            for key in ("latitude", "longitude"):
                params[key] = float(params[key])
            return parts.scheme, parts.netloc, parts.path, params
        if normalized_url(previous_url) == normalized_url(source["url"]):
            source = {**source, "url": previous_url}


    for attempt in range(1, ATTEMPTS + 1):
        if target.exists():
            metadata = download_raw.import_source(session, source)
        else:
            metadata = download_weather_file(session, source, limiter)

        error = weather_error(target, source["year"], hourly)


        if error is None:
            return metadata


        download_raw.logger.warning(
            "Niepoprawna odpowiedź Open-Meteo (%s): %s — usuwam, próba %d/%d",
            source["filename"],
            error,
            attempt,
            ATTEMPTS,
        )
        target.unlink()
        metadata_path.unlink(missing_ok=True)


    raise RuntimeError(
        f"Nie udało się pobrać poprawnej pogody: {source['filename']}"
    )



def main(dataset="openmeteo", hourly=HOURLY, model=None):
    codes = sorted(set().union(*(pm25_station_codes(year) for year in YEARS)))
    coordinates = station_coordinates(codes)
    limiter = WeightLimiter()
    results = []


    try:
        with download_raw.create_session(retry_statuses=RETRY_STATUSES) as session:
            for year in YEARS:
                for row in coordinates.iter_rows(named=True):
                    source = {
                        "dataset": f"{dataset}/{year}",
                        "year": year,
                        "provider": "Open-Meteo",
                        "url": build_url(row["szerokosc"], row["dlugosc"], year, hourly, model),
                        "filename": f"{row['kod_stacji']}.json",
                    }
                    results.append(import_weather(session, source, limiter, hourly))
    except RateLimited as exc:
        download_raw.logger.warning(
            "%s. Gotowe pliki: %d z %d.",
            exc,
            len(results),
            len(YEARS) * coordinates.height,
        )
        raise


    print(f"Stacje z pogodą: {len(results)}")


    return results



def main_era5():
    return main(ERA5_DATASET, ERA5_HOURLY, ERA5_MODEL)



if __name__ == "__main__":
    main_era5() if "era5" in sys.argv[1:] else main()