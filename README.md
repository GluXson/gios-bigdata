# GIOŚ — Big Data project

A pipeline for GIOŚ air quality measurements and hourly Open-Meteo weather for **2023–2025**. Goal: analyse and model hourly PM2.5. Project principles: simplicity, clarity, KISS/YAGNI and explicit processing rules.

## Getting started

Use the existing `.venv` environment and its Jupyter kernel. The notebooks don't install any libraries. Dependencies are listed in `requirements.txt`; install or change them in your own terminal.

```powershell
.venv\Scripts\python.exe -m jupyterlab
```

Run the notebooks in this order:

1. `01_raw_import.ipynb` — downloads the GIOŚ archives and the weather data. Weather is downloaded under a rate limit (see below); an interrupted download resumes when you run it again.
2. `02_bronze_gios.ipynb` — converts all years to Parquet.
3. `03_bronze_openmeteo.ipynb` — converts the weather data.
4. `04_profilowanie.ipynb` — profiles the whole range in DuckDB. Notes on historical 2024 observations are kept and marked as such; current results come from queries.
5. `05_silver.ipynb` — cleans the measurements and the weather data.
6. `06_inz_cech.ipynb` — joins the data and computes features continuously across all three years; also saves the coverage report and the benchmark slice.
7. `07_partycjonowanie_benchmark.ipynb` — a standalone experiment on the 2024 slice.
8. `08_gold.ipynb` — Gold layer: DuckDB sample and an 80/20 time-based split (quarterly blocks with an embargo).
9. `09_model_bazowy.ipynb` — baselines and **Iteration 1** (base model).
10. `10_model_zmiany.ipynb` — **Iteration 2** (improved model), ablation, tuning and an Iteration 1 vs 2 table; saves the `iteracja2` artifact for notebooks 11–13.
11. `11_test_porownania.ipynb` — additional tests for Iteration 2: horizon, loss function and weights, a three-day baseline.
12. `12_test_symulacja.ipynb` — 24 h forecast simulator built on Iteration 2.
13. `13_ewaluacja_chronologiczna.ipynb` — all models side by side in a chronological 2025 evaluation, plus experiments on Iteration 2. Requires ERA5 data (see “Chronological evaluation and ERA5”).

The pipeline alone, without profiling and the benchmark, can be run from the project folder:

```powershell
.venv\Scripts\python.exe -m scripts.download_raw
.venv\Scripts\python.exe -m scripts.download_openmeteo
.venv\Scripts\python.exe -m scripts.bronze_gios
.venv\Scripts\python.exe -m scripts.bronze_openmeteo
.venv\Scripts\python.exe -m scripts.silver_clean
.venv\Scripts\python.exe -m scripts.silver_features
```

Benchmark from the command line (parameters from `config/partition_benchmark.json`):

```powershell
.venv\Scripts\python.exe -m scripts.partition_benchmark
.venv\Scripts\python.exe -m scripts.partition_benchmark --scale 1
```

Tests, without installing any dependencies:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Configuration and files

`config/sources.json` is the only list of years and archive URLs. `scripts/pipeline_config.py` derives the date range and shared paths, and holds the explicit station code corrections and metadata additions. `config/partition_benchmark.json` contains all benchmark parameters (see Benchmark). The holiday calendar in `silver_features.py` covers the project range 2023–2025 plus the local New Year's Day 2026; extending the project beyond that range requires updating it.

| Layer     | Files                                                                                                                                              |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| RAW       | `data/raw/<rok>/pomiary_<rok>.zip`, `data/raw/stacje/metadane_stacji.xlsx`, `data/raw/openmeteo/<rok>/<stacja>.json`                               |
| BRONZE    | `data/bronze/pomiary_2023_2025.parquet`, `openmeteo_2023_2025.parquet`, `stacje.parquet`, `stanowiska.parquet`; plus yearly Parquet files of measurements |
| SILVER    | `data/silver/pomiary_2023_2025.parquet`, `openmeteo_2023_2025.parquet`, `pm25_pogoda_2023_2025.parquet`                                            |
| Coverage  | `data/silver/pokrycie_2023_2025.csv`: station, UTC year, grid hours, available cleaned PM2.5 measurements and coverage percentage                  |
| Benchmark | `data/silver/pm25_pogoda_2024.parquet` — a slice of the finished features from the full range                                                      |

Data files are kept out of Git. Downloads keep the originals together with their URL, download date, size and SHA-256. Valid existing files are reused. Weather data is also checked for a complete, ordered grid of the year's hours, including 29 February.

### Downloading weather data

Open-Meteo limits its free API by the number of calls, and the weight of a request grows with the number of days and variables. Instead of a fixed pause, `download_openmeteo` uses a weight limiter with per-minute, per-hour and per-day windows and a safety margin below the service limits. When the budget runs out and waiting would take more than 15 minutes, or the server responds with 429, the download stops with a message (`RateLimited`). Files already downloaded are kept, so running it again finishes the rest. The limiter only works within a single run; usage from earlier runs is detected only through a 429 response.

## Explicit rules and limitations

- The set of stations is the union of PM2.5 stations from all years, not their intersection. Full 2023–2025 weather is downloaded for every location. Weather from before a station started operating is reanalysis for that location, not a measurement from a working station.
- Missing PM2.5 stays NULL, including when a station is absent for a whole year. The coverage report never treats a missing measurement as zero concentration.
- The feature key is `(kod_stacji, data_czas_utc)`. The full grid has 26,304 hours per station. Lags and windows cross year boundaries; gaps in hours are not collapsed.
- GIOŚ uses CET, and the project reads each hourly timestamp as the end of the period: shifting by −2 h gives the start of the hour in UTC. The end-of-period assumption comes from the data. The first GIOŚ hour of 2023 maps to 2022-12-31 23:00 UTC and stays outside the analysis grid. 2026 is not downloaded, so the very end of 2025 (UTC) may have no PM2.5 measurement.
- Bronze keeps fractional seconds. The 2025 hourly sheets have a growing sub-minute drift (up to about 44 s). Silver aligns them to the start of the hour before cleaning and joining. A shift of a minute or more stops processing instead of silently fixing the data.
- The import handles an extra NO2 header row in 2023. Deposition is skipped for all years because it uses a different format and physical quantity.
- The codes `SlGoczaUzdro` and `SlRaciborzWP` are merged with their `MOB` counterparts from the dictionary; the existing corrections for Brzeg and Szczecin remain. Station `DsDusznSportMOB` gets its own coordinates and type additions from its [GIOŚ station page](https://powietrze.gios.gov.pl/pjp/current/station_details/info/10093); it is not treated as the older `DsDusznikMOB`. These additions are applied explicitly when downloading weather and building features, without changing the raw XLSX.
- The metadata is a single snapshot, not a historical dictionary for each year. Changes in station location and type need a separate assessment.
- Cleaning follows the project rules: missing measurement, duplicate, negative values, zero dust, PM2.5 constant for at least 12 hours, and isolated jumps above 50. A time gap breaks a sequence; the filter may also remove real episodes.
- The calendar is local (Europe/Warsaw); the time axis is UTC. [Christmas Eve has been a public holiday since 2025](https://www.pip.gov.pl/dla-pracodawcow/pytania-i-odpowiedzi/wigilia-dniem-wolnym-od-pracy) (from 1 February 2025).

## Benchmark

The benchmark is independent of the three-year analysis. It reads the 2024 slice, prepared **after** the features were computed with the December 2023 history. The slice covers the project's full union of stations, including those with missing measurements in 2024. Scaling (×1 and ×10 by default) copies records under new station IDs (suffix `_copyNNN`); it doesn't add years or new values. More stations is not the same as a longer history for each.

It compares A: flat Parquet, B: K station groups, C: 3K station groups. All variants share the same PyArrow writer, Snappy compression and row group settings. B and C are read through the glob `station_group=*/*.parquet`, so listing files counts towards query time — a real cost of more partitions. Scenarios: random subsets of 8 and 32 stations (the same stations for A, B and C) and an “all stations” control. It measures DuckDB `execute + fetchall`, excluding data preparation; the measurement order is randomised and the OS cache is not cleared. The `quick` validation mode checks the schema and row counts; `full` also checks that all values and keys match. Query results from A/B/C are compared outside the timing.

All parameters (scales, number of groups, scenarios, repetitions, warm-ups, threads, row group size, statistics, seed, small-difference threshold, memory limit, validation, data reuse, charts and column names) are in `config/partition_benchmark.json`; in the notebook they can be overridden in `OVERRIDES`. An unknown key in the file stops the run.

Prepared data is cached in `data/benchmark_cache/` (keyed by the recipe and the source's SHA-256) and reused until the write settings or the source change. Uncached data goes to `data/benchmark/`, reports to `reports/partition_benchmark/`. The report contains a CSV with timings and comparisons, a short interpretation (`interpretation.md`) and two bar charts: mean time with SD, and the time saved by B and C relative to A, in percent. The benchmark doesn't publish data for further analysis. Old 2024 partition folders are not a source for Gold.

## Further analysis and the model

Read `data/silver/pm25_pogoda_2023_2025.parquet`. Don't recompute lags after dropping missing values or sampling. In Gold, choose the horizon and features, how to handle missing values, and the time-based split. For a 24 h forecast, exclude 1–3 h lags and windows ending at t−1. Weather is reanalysis, not a forecast available at prediction time.

### Chronological evaluation and ERA5

`notebooks/13_ewaluacja_chronologiczna.ipynb` (logic in `scripts/ocena_chronologiczna.py`) evaluates the baselines, Iteration 1, Iteration 2 and the experiments chronologically: four forecast origins in 2025, training on the Gold sample with labels from before `origin − 24 h`, testing on all hours of the quarter. The test on random Gold blocks remains as a second column. The notebook needs the `iteracja2` artifact from notebook 10 and additional ERA5 variables, downloaded separately from the base weather data (same Open-Meteo limiter):

```powershell
.venv\Scripts\python.exe -m scripts.download_openmeteo era5
.venv\Scripts\python.exe -m scripts.bronze_openmeteo era5
```

The files go to `data/raw/openmeteo_era5/<rok>/<stacja>.json` and `data/bronze/openmeteo_era5_2023_2025.parquet`. The model is set explicitly (`models=era5`), because `boundary_layer_height` doesn't exist in the default `best_match`; the Open-Meteo archive is missing this variable for the first half of 2024.

### Iterations and experiments

An **iteration** is an accepted version of the model; an **experiment** is a single change tested against the current iteration, which may be rejected. Baselines (training mean, 24 h persistence) are not iterations. MAE is in µg/m³; “chron.” is the chronological 2025 evaluation from notebook 13.

| Id | Change | Compared with | MAE Gold test | MAE chron. | Decision |
|---|---|---|---|---|---|
| Iteration 1 | direct model, 29 Gold features | persistence (6.82 / 7.67) | 4.56 | 5.74 | accepted (base model) |
| Iteration 2 | change model: target = ratio to the previous day, 53 features, tuning | Iteration 1 | 4.48 | 5.44 | accepted (improved model, simulator) |
| E1 | L1 loss (`absolute_error`) | Iteration 2 | 4.37 | 5.30 | MAE improves by 2.6%, RMSE gets worse |
| E2 | 6 ERA5 variables | Iteration 2 | 4.37 | 5.34 | MAE improves by 1.9% |
| E3 | E1 + E2 | Iteration 2 | 4.29 | 5.19 | candidate for Iteration 3 (−4.7%); the simulator stays on Iteration 2 |

An earlier line of the direct model (commit `42a1ace`, replaced in `f91442f`) went from 8 features (Gold MAE 5.89) to 4.40 through successive features, tuning, PM2.5 windows, station code and stagnation. L1 loss, neighbouring stations and ERA5 were also tested chronologically on it (MAE 5.60 → 5.13). Neighbouring stations made it into Iteration 2; L1 and ERA5 are experiments E1–E2.

Sources: [GIOŚ — Measurement data bank](https://powietrze.gios.gov.pl/pjp/archives), [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api); weather data licensed under CC BY 4.0.
