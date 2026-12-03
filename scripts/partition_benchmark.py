"""Benchmark partycjonowania ABC: A plik płaski, B K grup stacji, C 3K grup stacji.

Parametry eksperymentu są w config/partition_benchmark.json.
ABC mają wspólny writer PyArrow, kompresję Snappy, statystyki i rozmiar grup wierszy.
Czas obejmuje DuckDB execute().fetchall(); przygotowanie, walidacja i porównanie wyników są poza pomiarem.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from uuid import uuid4

import duckdb
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "partition_benchmark.json"

CONFIGS = ["A", "B", "C"]
LABELS = {"A": "A - plik płaski", "B": "B - K grup", "C": "C - 3K grup"}
PAIRS = [("A", "B"), ("A", "C"), ("C", "B")]
COLORS = {"A": "#4C78A8", "B": "#2CA58D", "C": "#E39C37"}
RESULT_COLUMNS = [
    "godzina",
    "srednie_pm25",
    "srednia_temperatura",
    "srednie_pm25_lag24",
    "liczba_godzin",
    "liczba_pomiarow",
]
PREPARATION_VERSION = "groups-3x-copy-ids-glob-v1"

DEFAULTS = {
    "source_path": "data/silver/pm25_pogoda_2024.parquet",
    "scale_factors": [1, 10],
    "run_label": "partition-test",
    "group_count": 8,
    "scenario_sizes": [8, 32],
    "repeats": 20,
    "warmups": 3,
    "threads": None,
    "row_group_size": 122880,
    "write_statistics": False,
    "seed": 42,
    "small_difference_percent": 5.0,
    "memory_limit": None,
    "validation_mode": "quick",
    "reuse_prepared_data": True,
    "generate_plots": True,
    "columns": {
        "station": "kod_stacji",
        "time": "data_czas_utc",
        "pm25": "pm25",
        "hour": "godzina",
        "temperature": "temperature_2m",
        "lag24": "pm25_lag24",
    },
}



def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def identifier(value):
    return '"' + str(value).replace('"', '""') + '"'


def save_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Brak wierszy do zapisania w CSV")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def checked_int(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} musi być liczbą całkowitą")
    if value < minimum:
        raise ValueError(f"{name} musi być >= {minimum}")
    return int(value)


def file_state(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def fingerprint(path):
    path = Path(path)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Źródło zmieniło się podczas liczenia SHA-256")
    return {"bytes": after.st_size, "mtime_ns": after.st_mtime_ns, "sha256": digest.hexdigest()}


def cached_fingerprint(source, cache_root):
    state = file_state(source)
    key = hashlib.sha256(str(Path(source).resolve()).encode()).hexdigest()
    index = Path(cache_root) / f"source-{key}.json"
    if index.is_file():
        try:
            saved = json.loads(index.read_text(encoding="utf-8"))
            if saved["state"] == state:
                return saved["fingerprint"]
        except (ValueError, KeyError, OSError):
            pass
    print("SHA-256 źródła: pierwszy odczyt lub zmieniony plik", flush=True)
    result = fingerprint(source)
    if file_state(source) != state:
        raise RuntimeError("Źródło zmieniło się podczas identyfikacji")
    save_json(index, {"state": state, "fingerprint": result})
    return result


def cache_files(data):
    return {p.relative_to(data).as_posix(): file_state(p) for p in sorted(Path(data).rglob("*.parquet"))}


def check_source(ctx):
    if file_state(ctx["original_source"]) != ctx["original_state"]:
        raise RuntimeError("Oryginalne źródło zmieniło się podczas eksperymentu")
    if file_state(ctx["source"]) != ctx["source_state"]:
        raise RuntimeError("Źródło eksperymentu zmieniło się podczas eksperymentu")


def assert_same(a, b):
    if len(a) != len(b):
        raise AssertionError("Różna liczba wierszy wynikowych")
    for i, (ra, rb) in enumerate(zip(a, b)):
        if len(ra) != len(rb):
            raise AssertionError(f"Różna liczba kolumn w wierszu {i}")
        for j, (va, vb) in enumerate(zip(ra, rb)):
            if va is None or vb is None:
                equal = va is None and vb is None
            elif isinstance(va, Real) and isinstance(vb, Real):
                if isinstance(va, Integral) and isinstance(vb, Integral):
                    equal = va == vb
                else:
                    equal = (math.isnan(va) and math.isnan(vb)) or math.isclose(
                        va, vb, rel_tol=1e-9, abs_tol=1e-8
                    )
            else:
                equal = va == vb
            if not equal:
                raise AssertionError(f"Różny wynik [{i},{j}]: {va!r} != {vb!r}")



def load_config(path=CONFIG_PATH, **overrides):
    config = json.loads(json.dumps(DEFAULTS))
    path = Path(path)
    if path.is_file():
        loaded = json.loads(path.read_text(encoding="utf-8-sig"))
        unknown = set(loaded) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Nieznane klucze w konfiguracji: {sorted(unknown)}")
        config["columns"].update(loaded.pop("columns", {}))
        config.update(loaded)
    for key, value in overrides.items():
        if key not in DEFAULTS:
            raise ValueError(f"Nieznany parametr: {key}")
        config[key] = value
    return validate_config(config)


def validate_config(config):
    config["repeats"] = checked_int(config["repeats"], "repeats", 2)
    config["warmups"] = checked_int(config["warmups"], "warmups", 0)
    config["group_count"] = checked_int(config["group_count"], "group_count", 1)
    config["row_group_size"] = checked_int(config["row_group_size"], "row_group_size", 1)
    config["seed"] = checked_int(config["seed"], "seed", 0)
    config["threads"] = checked_int(
        min(4, os.cpu_count() or 1) if config["threads"] is None else config["threads"], "threads", 1
    )
    scales = [checked_int(n, "scale_factors", 1) for n in config["scale_factors"]]
    if not scales or len(set(scales)) != len(scales):
        raise ValueError("scale_factors: niepusta lista bez powtórzeń")
    config["scale_factors"] = scales
    config["scenario_sizes"] = sorted({checked_int(n, "scenario_sizes", 1) for n in config["scenario_sizes"]})
    if config["validation_mode"] not in ("quick", "full"):
        raise ValueError("validation_mode: quick lub full")
    for key in ("write_statistics", "reuse_prepared_data", "generate_plots"):
        if not isinstance(config[key], bool):
            raise TypeError(f"{key} musi być bool")
    pct = config["small_difference_percent"]
    if isinstance(pct, bool) or not isinstance(pct, Real) or not math.isfinite(pct) or pct < 0:
        raise ValueError("Niepoprawny small_difference_percent")
    if not all(isinstance(config["columns"].get(k), str) for k in DEFAULTS["columns"]):
        raise ValueError("columns: wymagane stacja, czas, pm25, godzina, temperatura, lag24")
    if not str(config["run_label"]).replace("-", "").replace("_", "").isalnum():
        raise ValueError("run_label: tylko litery ASCII, cyfry, - i _")
    return config



def parquet_reader(path, partitioned=False):
    path = Path(path)
    if not partitioned:
        return f"read_parquet({literal(path.as_posix())}, hive_partitioning=false)"
    pattern = (path / "station_group=*" / "*.parquet").as_posix()
    return (
        f"read_parquet({literal(pattern)}, hive_partitioning=true, "
        "hive_types={'station_group': INTEGER})"
    )


def build_scaled_source(con, source, data_dir, factor, row_group_size, station_col):
    factor = checked_int(factor, "scale_factor", 1)
    with pq.ParquetFile(source) as handle:
        n = handle.metadata.num_rows
    if not n:
        raise ValueError("Puste źródło")
    reader = parquet_reader(source)
    if factor == 1:
        return {"scale_factor": 1, "original_source": str(source), "source": str(source),
                "original_rows": n, "expected_rows": n, "actual_rows": n, "synthetic": False}
    target = Path(data_dir) / f"{Path(source).stem}_x{factor}.parquet"
    if target.exists():
        raise FileExistsError(target)
    station = identifier(station_col)
    copies = [
        f"SELECT * REPLACE ({station} || '_copy{i:03d}' AS {station}) FROM {reader}"
        for i in range(1, factor + 1)
    ]
    temporary = target.with_suffix(".partial")
    try:
        con.execute(
            f"COPY ({' UNION ALL '.join(copies)}) TO {literal(temporary.as_posix())} "
            f"(FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE {row_group_size})"
        )
        with pq.ParquetFile(temporary) as handle:
            actual = handle.metadata.num_rows
        if actual != factor * n:
            raise AssertionError("Skalowanie nie zachowało liczby rekordów")
        temporary.rename(target)
    finally:
        temporary.unlink(missing_ok=True)
    return {"scale_factor": factor, "original_source": str(source), "source": str(target),
            "original_rows": n, "expected_rows": factor * n, "actual_rows": actual,
            "synthetic": True, "method": "N copies, station suffix _copyNNN, other columns unchanged"}


def balanced_station_groups(station_counts, group_count):
    group_count = checked_int(group_count, "group_count", 1)
    pairs = [(str(s), checked_int(c, "station_rows", 1)) for s, c in station_counts]
    if not pairs or len({s for s, _ in pairs}) != len(pairs):
        raise ValueError("Brak stacji lub zduplikowana stacja")
    k = min(group_count, len(pairs))
    loads = [0] * k
    mapping = {}
    for station, count in sorted(pairs, key=lambda x: (-x[1], x[0])):
        group = min(range(k), key=lambda g: (loads[g], g))
        mapping[station] = group
        loads[group] += count
    return mapping, loads


def configure_readers(ctx):
    bfiles = sorted(ctx["grouped"].glob("station_group=*/*.parquet"))
    cfiles = sorted(ctx["partitioned"].glob("station_group=*/*.parquet"))
    if not bfiles or not cfiles:
        raise FileNotFoundError("Brak zapisów B lub C")
    ctx["readers"] = {
        "A": parquet_reader(ctx["flat"]),
        "B": parquet_reader(ctx["grouped"], True),
        "C": parquet_reader(ctx["partitioned"], True),
    }
    for key in ("queries", "scenarios", "expected", "variants"):
        ctx.pop(key, None)
    return ctx["readers"]


def write_variants(ctx):
    check_source(ctx)
    cols = ctx["cfg"]["columns"]
    if ctx["reused"]:
        saved = ctx["cached_manifest"]
        for key in ("columns", "station_groups", "c_station_groups", "actual_group_count", "actual_c_group_count"):
            ctx[key] = saved[key]
        static = ctx["data"] / "static_reports"
        if static.is_dir():
            for path in static.iterdir():
                if path.is_file():
                    shutil.copy2(path, ctx["report"] / path.name)
        configure_readers(ctx)
        return inspect_storage(ctx)

    targets = [ctx["flat"], ctx["grouped"], ctx["partitioned"]]
    if any(p.exists() for p in targets):
        raise FileExistsError("Zapisy już istnieją. Utwórz nowy kontekst.")

    frame = pl.read_parquet(ctx["source"])
    missing = set(ctx["required"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Brak kolumn: {sorted(missing)}")
    if "station_group" in frame.columns:
        raise ValueError("station_group to zarezerwowana nazwa techniczna")
    st, tm = cols["station"], cols["time"]
    if frame.is_empty() or frame[st].null_count() or frame[tm].null_count():
        raise ValueError("Puste dane lub NULL w kluczu")
    if frame[st].dtype != pl.String:
        raise TypeError(f"{st} musi mieć typ String")
    if ctx["cfg"]["validation_mode"] == "full" and frame.select(pl.struct(st, tm).is_duplicated().any()).item():
        raise ValueError("Duplikaty klucza stacja-czas")

    station_counts = list(frame.group_by(st).len().sort(st).iter_rows())
    mapping, loads = balanced_station_groups(station_counts, ctx["cfg"]["group_count"])
    cmapping, cloads = balanced_station_groups(station_counts, 3 * ctx["cfg"]["group_count"])
    ctx["columns"], ctx["station_groups"], ctx["c_station_groups"] = frame.columns, mapping, cmapping
    ctx["actual_c_group_count"], ctx["actual_group_count"] = len(cloads), len(loads)

    table = frame.sort(st, tm).to_arrow().combine_chunks()
    del frame
    station_tables, offset = {}, 0
    for station, count in station_counts:
        station_tables[station] = table.slice(offset, count)
        offset += count

    options = dict(
        compression="snappy",
        write_statistics=ctx["cfg"]["write_statistics"],
        row_group_size=ctx["cfg"]["row_group_size"],
    )
    with TemporaryDirectory(dir=ctx["data"], prefix="write-") as temp:
        temp = Path(temp)
        a, b, c = temp / "A.parquet", temp / "B", temp / "C"
        b.mkdir()
        c.mkdir()
        pq.write_table(table, a, **options)
        for out, groups_n, map_ in ((b, len(loads), mapping), (c, len(cloads), cmapping)):
            for group in range(groups_n):
                folder = out / f"station_group={group}"
                folder.mkdir()
                tables = [station_tables[s] for s in sorted(map_) if map_[s] == group]
                pq.write_table(pa.concat_tables(tables), folder / "part-0.parquet", **options)
        check_source(ctx)
        moved = []
        try:
            for src, dst in ((a, ctx["flat"]), (b, ctx["grouped"]), (c, ctx["partitioned"])):
                src.rename(dst)
                moved.append(dst)
        except BaseException:
            for path in reversed(moved):
                shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
            raise

    save_csv(ctx["report"] / "station_groups.csv",
             [{"kod_stacji": s, "station_group": mapping[s], "rows": n} for s, n in station_counts])
    save_csv(ctx["report"] / "station_groups_C.csv",
             [{"kod_stacji": s, "station_group": cmapping[s], "rows": n} for s, n in station_counts])
    save_json(ctx["report"] / "layout.json", {
        "columns": ctx["columns"], "A": "flat", "B": "balanced station groups",
        "C": "3K balanced station groups", "group_rows": loads, "c_group_rows": cloads,
        "technical_column": "station_group is excluded from the logical schema",
    })
    static = ctx["data"] / "static_reports"
    static.mkdir(exist_ok=True)
    for name in ("station_groups.csv", "station_groups_C.csv", "layout.json"):
        shutil.copy2(ctx["report"] / name, static / name)
    configure_readers(ctx)
    return inspect_storage(ctx)


def inspect_storage(ctx):
    filesets = {
        "A": [ctx["flat"]],
        "B": sorted(ctx["grouped"].glob("station_group=*/*.parquet")),
        "C": sorted(ctx["partitioned"].glob("station_group=*/*.parquet")),
    }
    totals, details, groups, tree = [], [], [], []
    for variant, paths in filesets.items():
        if not paths:
            raise AssertionError(f"Brak plików {variant}")
        nrows = nbytes = ngroups = 0
        tree.append(variant)
        for path in paths:
            with pq.ParquetFile(path) as handle:
                meta = handle.metadata
                size = path.stat().st_size
                nrows += meta.num_rows
                nbytes += size
                ngroups += meta.num_row_groups
                details.append({"variant": variant, "file": path.relative_to(ctx["data"]).as_posix(),
                                "rows": meta.num_rows, "bytes": size, "row_groups": meta.num_row_groups})
                tree.append(f"  {path.relative_to(ctx['data']).as_posix()} | {meta.num_rows} wierszy | {size} B")
                for g in range(meta.num_row_groups):
                    rg = meta.row_group(g)
                    groups.append({"variant": variant, "file": path.relative_to(ctx["data"]).as_posix(),
                                   "row_group": g, "rows": rg.num_rows})
                    for c in range(rg.num_columns):
                        if rg.column(c).compression != "SNAPPY":
                            raise AssertionError(f"Kompresja inna niż Snappy: {path}")
        totals.append({"variant": variant, "files": len(paths), "rows": nrows, "bytes": nbytes, "row_groups": ngroups})
    for variant, expected in (("B", ctx["actual_group_count"]), ("C", ctx["actual_c_group_count"])):
        if next(r["files"] for r in totals if r["variant"] == variant) != expected:
            raise AssertionError(f"Nieprawidłowa liczba partycji {variant}")
    if len({r["rows"] for r in totals}) != 1:
        raise AssertionError("Różna liczba wierszy ABC")
    save_csv(ctx["report"] / "storage.csv", totals)
    save_csv(ctx["report"] / "partition_files.csv", details)
    save_csv(ctx["report"] / "row_groups.csv", groups)
    (ctx["report"] / "directory_tree.txt").write_text("\n".join(tree), encoding="utf-8")
    return {"storage": pl.DataFrame(totals), "files": pl.DataFrame(details)}



def create_context(config, scale_factor, root=ROOT):
    root = Path(root).resolve()
    scale_factor = checked_int(scale_factor, "scale_factor", 1)
    source = Path(config["source_path"])
    source = source if source.is_absolute() else root / source
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)

    original_state = file_state(source)
    cache_root = root / "data" / "benchmark_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    original_fp = cached_fingerprint(source, cache_root)
    recipe = {
        "version": PREPARATION_VERSION,
        "source_sha256": original_fp["sha256"],
        "scale_factor": scale_factor,
        "group_count": config["group_count"],
        "c_group_count": 3 * config["group_count"],
        "row_group_size": config["row_group_size"],
        "write_statistics": config["write_statistics"],
        "columns": config["columns"],
        "pyarrow": package_version("pyarrow"),
        "polars": package_version("polars"),
        "duckdb": package_version("duckdb"),
    }
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:24]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    reuse = config["reuse_prepared_data"]
    data = cache_root / key if reuse else root / "data" / "benchmark" / f"x{scale_factor}-{stamp}"
    report = root / "reports" / "partition_benchmark" / f"{config['run_label']}-x{scale_factor}-{stamp}"

    con = None
    try:
        cached = None
        manifest_path = data / "prepared.json"
        if reuse and manifest_path.is_file():
            try:
                candidate = json.loads(manifest_path.read_text(encoding="utf-8"))
                if candidate["recipe"] == recipe and candidate["files"] == cache_files(data):
                    cached = candidate
            except (OSError, KeyError, ValueError):
                pass
        if cached is None and data.exists():
            shutil.rmtree(data)
        data.mkdir(parents=True, exist_ok=True)
        report.mkdir(parents=True, exist_ok=False)

        con = duckdb.connect()
        con.execute(f"SET threads = {config['threads']}")
        if config["memory_limit"] is not None:
            con.execute(f"SET memory_limit = {literal(config['memory_limit'])}")

        if cached is None:
            print(f"Przygotowanie źródła {scale_factor}x", flush=True)
            scaling = build_scaled_source(con, source, data, scale_factor, config["row_group_size"],
                                          config["columns"]["station"])
        else:
            print(f"Cache {scale_factor}x: pomijam generowanie i zapis ABC", flush=True)
            scaling = dict(cached["scaling"])
        scaling["original_source"] = str(source)
        experiment_source = Path(scaling["source"])

        cols = config["columns"]
        ctx = {
            "root": root, "cfg": config, "required": list(cols.values()),
            "source": experiment_source, "original_source": source,
            "original_state": original_state, "source_state": file_state(experiment_source),
            "flat": data / "A_flat.parquet", "grouped": data / "B_grouped", "partitioned": data / "C_grouped",
            "data": data, "report": report, "con": con, "scale_factor": scale_factor,
            "scaling": scaling, "cache_recipe": recipe, "cached_manifest": cached,
            "reused": cached is not None,
        }
        check_source(ctx)
        save_json(report / "scaling.json", scaling)
        save_json(report / "environment.json", {
            "created_utc": stamp, "source": str(source), "source_fingerprint": original_fp,
            "preparation_recipe": recipe, "reused": ctx["reused"], "python": platform.python_version(),
            "platform": platform.platform(), "config": config,
            "timing": "execute + fetchall; result comparison outside timer; OS cache not cleared",
        })
        return ctx
    except BaseException:
        if con is not None:
            con.close()
        raise



def logical_reader(ctx, variant):
    columns = ", ".join(map(identifier, ctx["columns"]))
    return f"SELECT {columns} FROM {ctx['readers'][variant]}"


def verify_data(ctx, report_name="validation.json"):
    check_source(ctx)
    con = ctx["con"]
    cols = ctx["cfg"]["columns"]
    readers = {"source": parquet_reader(ctx["source"])}
    readers.update({v: f"({logical_reader(ctx, v)})" for v in CONFIGS})
    schemas = {v: [(r[0], r[1]) for r in con.execute(f"DESCRIBE SELECT * FROM {reader}").fetchall()]
               for v, reader in readers.items()}
    if any(s != schemas["source"] for s in schemas.values()):
        raise AssertionError("Niezgodne schematy logiczne")

    counts = {"source": ctx["scaling"]["actual_rows"]}
    for v, paths in (("A", [ctx["flat"]]),
                     ("B", list(ctx["grouped"].glob("station_group=*/*.parquet"))),
                     ("C", list(ctx["partitioned"].glob("station_group=*/*.parquet")))):
        total = 0
        for path in paths:
            with pq.ParquetFile(path) as handle:
                total += handle.metadata.num_rows
        counts[v] = total
    if not counts["source"] or len(set(counts.values())) != 1:
        raise AssertionError("Różne liczby wierszy lub pusty zbiór")

    full = ctx["cfg"]["validation_mode"] == "full"
    if full:
        key = f"{identifier(cols['station'])}, {identifier(cols['time'])}"
        for v, reader in readers.items():
            invalid = con.execute(
                f"SELECT count(*) FROM (SELECT {key} FROM {reader} GROUP BY 1, 2 "
                f"HAVING count(*) > 1 OR {identifier(cols['station'])} IS NULL OR {identifier(cols['time'])} IS NULL)"
            ).fetchone()[0]
            if invalid:
                raise AssertionError(f"Niepoprawne klucze {v}")
        select = ", ".join(map(identifier, ctx["columns"]))
        for v in CONFIGS:
            for left, right in ((readers["source"], readers[v]), (readers[v], readers["source"])):
                diff = con.execute(
                    f"SELECT count(*) FROM (SELECT {select} FROM {left} EXCEPT ALL SELECT {select} FROM {right})"
                ).fetchone()[0]
                if diff:
                    raise AssertionError(f"Różne dane {v}")
        for v, mapping in (("B", ctx["station_groups"]), ("C", ctx["c_station_groups"])):
            cases = " ".join(f"WHEN {literal(s)} THEN {g}" for s, g in sorted(mapping.items()))
            invalid = con.execute(
                f"SELECT count(*) FROM {ctx['readers'][v]} "
                f"WHERE station_group IS DISTINCT FROM CASE {identifier(cols['station'])} {cases} ELSE NULL END"
            ).fetchone()[0]
            if invalid:
                raise AssertionError(f"Niepoprawne przypisanie grup {v}")

    result = {
        "status": "OK", "mode": ctx["cfg"]["validation_mode"], "source_rows": counts["source"],
        "A_rows": counts["A"], "B_rows": counts["B"], "C_rows": counts["C"],
        "checked_columns": len(ctx["columns"]), "full_value_equality_checked": full,
        "key_uniqueness_checked": full, "group_assignment_scanned": full,
        "note": "Quick: schematy i liczby wierszy ze stopek. Wyniki zapytań ABC porównywane poza timerem.",
    }
    save_json(ctx["report"] / report_name, result)
    if not ctx["reused"]:
        save_json(ctx["data"] / "prepared.json", {
            "recipe": ctx["cache_recipe"], "scaling": ctx["scaling"], "columns": ctx["columns"],
            "station_groups": ctx["station_groups"], "c_station_groups": ctx["c_station_groups"],
            "actual_group_count": ctx["actual_group_count"], "actual_c_group_count": ctx["actual_c_group_count"],
            "files": cache_files(ctx["data"]), "validation_mode": ctx["cfg"]["validation_mode"],
        })
    check_source(ctx)
    return result



def query(reader, cols, stations=None, station_groups=None):
    predicates = []
    if stations is not None:
        if isinstance(stations, (str, bytes)):
            raise TypeError("stations musi być listą kodów")
        stations = list(stations)
        if not stations or any(not isinstance(s, str) or not s for s in stations):
            raise ValueError("Nieprawidłowa lista stacji")
        predicates.append(f"{identifier(cols['station'])} IN ({', '.join(map(literal, stations))})")
    if station_groups is not None:
        if stations is None:
            raise ValueError("Filtr grup stosujemy tylko z filtrem stacji")
        groups = sorted(checked_int(g, "station_group", 0) for g in station_groups)
        predicates.insert(0, f"station_group IN ({', '.join(map(str, groups))})")
    where = f"WHERE {' AND '.join(predicates)}" if predicates else ""
    h, t, p, lag = (identifier(cols[k]) for k in ("hour", "temperature", "pm25", "lag24"))
    return (
        f"SELECT {h} AS godzina, AVG({p}) AS srednie_pm25, AVG({t}) AS srednia_temperatura, "
        f"AVG({lag}) AS srednie_pm25_lag24, COUNT(*) AS liczba_godzin, COUNT({p}) AS liczba_pomiarow "
        f"FROM {reader} {where} GROUP BY {h} ORDER BY {h}"
    )


def prepare_scenarios(ctx):
    check_source(ctx)
    cols = ctx["cfg"]["columns"]
    stations = sorted(ctx["station_groups"])
    random.Random(ctx["cfg"]["seed"]).shuffle(stations)
    sizes = [n for n in ctx["cfg"]["scenario_sizes"] if n <= len(stations)]
    if not sizes:
        sizes = [max(1, len(stations) // 2)]
    scenarios = [
        {"id": f"q{i:02d}", "scenario": f"{n} stacji", "stations": stations[:n],
         "selected_stations": n, "total_stations": len(stations)}
        for i, n in enumerate(sizes, 1)
    ]
    scenarios.append({"id": "control", "scenario": "wszystkie stacje", "stations": None,
                      "selected_stations": len(stations), "total_stations": len(stations)})
    ctx["scenarios"], ctx["variants"] = scenarios, list(CONFIGS)
    ctx["queries"], ctx["expected"] = {}, {}
    con = ctx["con"]
    full_a = con.execute(query(ctx["readers"]["A"], cols)).fetchall()
    for item in scenarios:
        selected = item["stations"]
        if selected is None:
            item["selected_groups"] = len(set(ctx["station_groups"].values()))
            item["selected_cgroups"] = ctx["actual_c_group_count"]
            groups = cgroups = None
        else:
            groups = sorted({ctx["station_groups"][s] for s in selected})
            cgroups = sorted({ctx["c_station_groups"][s] for s in selected})
            item["selected_groups"], item["selected_cgroups"] = len(groups), len(cgroups)
        queries = {
            "A": query(ctx["readers"]["A"], cols, selected),
            "B": query(ctx["readers"]["B"], cols, selected, groups),
            "C": query(ctx["readers"]["C"], cols, selected, cgroups),
        }
        filtered_a = full_a if selected is None else con.execute(queries["A"]).fetchall()
        for config, sql in queries.items():
            expected = filtered_a
            actual = expected if config == "A" else con.execute(sql).fetchall()
            assert_same(expected, actual)
            ctx["queries"][(item["id"], config)] = sql
            ctx["expected"][(item["id"], config)] = expected
            (ctx["report"] / f"{item['id']}_{config}.sql").write_text(sql, encoding="utf-8")
            plan = con.execute("EXPLAIN " + sql).fetchall()
            (ctx["report"] / f"plan_{item['id']}_{config}.txt").write_text(
                "\n".join(str(r[-1]) for r in plan), encoding="utf-8")
        save_csv(ctx["report"] / f"aggregation_{item['id']}_selected.csv",
                 (dict(zip(RESULT_COLUMNS, row)) for row in filtered_a))
    save_csv(ctx["report"] / "aggregation_all.csv", (dict(zip(RESULT_COLUMNS, r)) for r in full_a))
    save_json(ctx["report"] / "scenarios.json", scenarios)
    save_json(ctx["report"] / "protocol.json", {
        "configs": CONFIGS, "B_groups": ctx["actual_group_count"], "C_groups": ctx["actual_c_group_count"],
        "BC_filters": "station_group IN (...) AND kod_stacji IN (...)",
        "same_work": "Same selected stations for ABC in every scenario",
        "reader": "glob po station_group=*/*.parquet (listowanie plików wchodzi w czas zapytania)",
        "plans": "EXPLAIN only", "validation_mode": ctx["cfg"]["validation_mode"],
        "scenario_sizes": "Count station IDs in current dataset, including copies",
    })
    return pl.DataFrame(scenarios)


def run_benchmark(ctx):
    if not ctx.get("queries"):
        raise RuntimeError("Najpierw prepare_scenarios(ctx)")
    check_source(ctx)
    rng = random.Random(ctx["cfg"]["seed"])
    con, repeats = ctx["con"], ctx["cfg"]["repeats"]
    keys = list(ctx["queries"])
    for _ in range(ctx["cfg"]["warmups"]):
        rng.shuffle(keys)
        for key in keys:
            assert_same(ctx["expected"][key], con.execute(ctx["queries"][key]).fetchall())
    rows = []
    for iteration in range(1, repeats + 1):
        print(f"Powtórzenie {iteration}/{repeats}", flush=True)
        scenarios = list(ctx["scenarios"])
        rng.shuffle(scenarios)
        for item in scenarios:
            configs = list(CONFIGS)
            rng.shuffle(configs)
            for position, config in enumerate(configs, 1):
                key = (item["id"], config)
                start = perf_counter_ns()
                actual = con.execute(ctx["queries"][key]).fetchall()
                elapsed = (perf_counter_ns() - start) / 1_000_000
                assert_same(ctx["expected"][key], actual)
                rows.append({"id": item["id"], "scenario": item["scenario"], "iteration": iteration,
                             "variant": config, "scope": "all" if item["stations"] is None else "selected",
                             "position_in_round": position, "time_ms": elapsed, "result_rows": len(actual)})
    check_source(ctx)
    save_csv(ctx["report"] / "timings_raw.csv", rows)
    return pl.DataFrame(rows)


def summarize(ctx, timings):
    raw = timings.to_dicts()
    repeats = ctx["cfg"]["repeats"]
    expected_keys = {(s["id"], v, i) for s in ctx["scenarios"] for v in CONFIGS for i in range(1, repeats + 1)}
    seen = set()
    scenarios = {s["id"]: s for s in ctx["scenarios"]}
    for r in raw:
        key = (r["id"], r["variant"], r["iteration"])
        scope = "all" if scenarios[r["id"]]["stations"] is None else "selected"
        if key not in expected_keys or key in seen or r["scope"] != scope or not math.isfinite(r["time_ms"]) or r["time_ms"] <= 0:
            raise ValueError(f"Nieprawidłowy lub zduplikowany pomiar {r}")
        seen.add(key)
    if seen != expected_keys:
        raise ValueError("Brakuje pomiarów")

    rows, indexed = [], {}
    for item in ctx["scenarios"]:
        for variant in CONFIGS:
            data = [r for r in raw if r["id"] == item["id"] and r["variant"] == variant]
            times = [r["time_ms"] for r in data]
            row = {"id": item["id"], "scenario": item["scenario"], "variant": variant, "scope": data[0]["scope"],
                   "repeats": len(times), "mean_ms": statistics.mean(times), "median_ms": statistics.median(times),
                   "std_ms": statistics.stdev(times), "min_ms": min(times), "max_ms": max(times)}
            rows.append(row)
            indexed[(item["id"], variant)] = row

    comparisons = []
    small_pct = float(ctx["cfg"]["small_difference_percent"])
    for item in ctx["scenarios"]:
        for baseline, target in PAIRS:
            a, b = indexed[(item["id"], baseline)], indexed[(item["id"], target)]
            base_t = {r["iteration"]: r["time_ms"] for r in raw if r["id"] == item["id"] and r["variant"] == baseline}
            targ_t = {r["iteration"]: r["time_ms"] for r in raw if r["id"] == item["id"] and r["variant"] == target}
            diffs = [base_t[i] - targ_t[i] for i in sorted(base_t)]
            delta = a["mean_ms"] - b["mean_ms"]
            gain = 100 * delta / a["mean_ms"]
            sd = statistics.stdev(diffs)
            small = abs(gain) <= small_pct or abs(delta) <= sd
            outcome = "small_or_variable" if small else ("improvement" if gain > 0 else "regression")
            comparisons.append({"id": item["id"], "scenario": item["scenario"], "scope": a["scope"],
                                "baseline": baseline, "target": target, "baseline_ms": a["mean_ms"],
                                "target_ms": b["mean_ms"], "time_saved_percent": gain,
                                "speedup": a["mean_ms"] / b["mean_ms"], "paired_sd_ms": sd, "outcome": outcome})
    save_csv(ctx["report"] / "summary.csv", rows)
    save_csv(ctx["report"] / "comparisons.csv", comparisons)
    ctx["comparison_rows"] = comparisons
    return pl.DataFrame(rows)



def make_plots(ctx, summary):
    import matplotlib.pyplot as plt

    rows = summary.to_dicts()
    scenarios = ctx["scenarios"]
    indexed = {(r["id"], r["variant"]): r for r in rows}
    x = range(len(scenarios))
    labels = [s["scenario"] for s in scenarios]
    figures = []

    fig, ax = plt.subplots(figsize=(11, 5.5))
    figures.append(fig)
    width = 0.26
    for j, v in enumerate(CONFIGS):
        ax.bar([i + (j - 1) * width for i in x], [indexed[(s["id"], v)]["mean_ms"] for s in scenarios],
               width=width, yerr=[indexed[(s["id"], v)]["std_ms"] for s in scenarios], capsize=3,
               label=LABELS[v], color=COLORS[v])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Czas [ms], średnia ± SD")
    ax.set_title(f"ABC: B = {ctx['actual_group_count']} grup, C = {ctx['actual_c_group_count']} grup")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ctx["report"] / "01_mean_times.png", dpi=160)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    figures.append(fig)
    for variant, offset in (("B", -0.19), ("C", 0.19)):
        values = [100 * (indexed[(s["id"], "A")]["mean_ms"] - indexed[(s["id"], variant)]["mean_ms"])
                  / indexed[(s["id"], "A")]["mean_ms"] for s in scenarios]
        bars = ax.bar([i + offset for i in x], values, width=0.38, color=COLORS[variant],
                      label=f"{variant} względem A")
        ax.bar_label(bars, labels=[f"{v:+.1f}%" for v in values], padding=3, fontsize=9)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Zysk czasu względem A [%] (dodatni = szybciej)")
    ax.set_title("Zysk czasu przy tych samych stacjach")
    ax.margins(y=0.15)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ctx["report"] / "02_time_saved.png", dpi=160)
    return figures


OUTCOME_TEXT = {"improvement": "poprawa", "regression": "pogorszenie", "small_or_variable": "różnica niewielka lub niestabilna"}


def describe_results(ctx, summary, storage):
    if "comparison_rows" not in ctx:
        raise RuntimeError("Najpierw summarize(ctx, timings)")
    sizes = {r["variant"]: r for r in storage["storage"].to_dicts()}
    lines = ["## Interpretacja wyników", "", "### Układy danych", ""]
    for v in CONFIGS:
        r = sizes[v]
        lines.append(f"- {LABELS[v]}: {r['rows']:,} wierszy, {r['files']} plików, {r['row_groups']} grup wierszy, {r['bytes'] / 1e6:.2f} MB.")
    lines += ["", "### Porównania (średni czas, zysk względem bazy, SD różnic sparowanych)", ""]
    totals = {v: {"improvement": 0, "regression": 0, "small_or_variable": 0} for v in ("B", "C")}
    for item in ctx["scenarios"]:
        head = item["scenario"]
        if item["stations"] is not None:
            head += f" (B: {item['selected_groups']}/{ctx['actual_group_count']} grup, C: {item['selected_cgroups']}/{ctx['actual_c_group_count']} grup)"
        lines += [f"**{head}**", ""]
        for r in (c for c in ctx["comparison_rows"] if c["id"] == item["id"]):
            lines.append(
                f"- {r['target']} vs {r['baseline']}: {r['target_ms']:.2f} ms vs {r['baseline_ms']:.2f} ms, "
                f"zysk {r['time_saved_percent']:+.1f}%, SD {r['paired_sd_ms']:.2f} ms, {OUTCOME_TEXT[r['outcome']]}."
            )
            if r["baseline"] == "A" and r["target"] in totals:
                totals[r["target"]][r["outcome"]] += 1
        lines.append("")
    lines += ["### Podsumowanie", ""]
    for v, t in totals.items():
        lines.append(f"- {v} vs A: poprawa w {t['improvement']}, pogorszenie w {t['regression']}, różnica niewielka w {t['small_or_variable']} scenariuszach.")
    for v in ("B", "C"):
        lines.append(f"- Zmiana rozmiaru {v} vs A: {100 * (sizes[v]['bytes'] - sizes['A']['bytes']) / sizes['A']['bytes']:+.2f}%.")
    lines += [
        "",
        f"Uwagi: walidacja {ctx['cfg']['validation_mode']}, cache danych {'użyty' if ctx['reused'] else 'nowy'}, "
        f"próg niewielkiej zmiany {ctx['cfg']['small_difference_percent']}% lub różnica ≤ SD różnic sparowanych (reguła opisowa, nie test istotności). "
        "Cache systemu nie był czyszczony, a EXPLAIN pokazuje plan i pruning, nie fizycznie odczytane bajty.",
    ]
    text = "\n".join(lines)
    (ctx["report"] / "interpretation.md").write_text(text, encoding="utf-8")
    return text



def run_experiment(config, scale_factor=1, root=ROOT):
    ctx = create_context(config, scale_factor, root)
    stage_times = {}

    def stage(label, function):
        print(label, flush=True)
        start = perf_counter_ns()
        result = function()
        stage_times[label] = (perf_counter_ns() - start) / 1e9
        print(f"OK {label} {stage_times[label]:.2f} s", flush=True)
        return result

    try:
        storage = stage("Zapis lub odczyt cache ABC", lambda: write_variants(ctx))
        validation = stage(f"Walidacja {config['validation_mode']}", lambda: verify_data(ctx))
        stage("Scenariusze i EXPLAIN", lambda: prepare_scenarios(ctx))
        timings = stage("Benchmark", lambda: run_benchmark(ctx))
        summary = summarize(ctx, timings)
        if config["generate_plots"]:
            try:
                figures = make_plots(ctx, summary)
            except ModuleNotFoundError as exc:
                if exc.name != "matplotlib":
                    raise
                print("Brak matplotlib - pomijam wykresy", flush=True)
            else:
                import matplotlib.pyplot as plt
                for fig in figures:
                    plt.close(fig)
        text = describe_results(ctx, summary, storage)
        save_json(ctx["report"] / "stage_times.json", stage_times)
        return {"report": ctx["report"], "data": ctx["data"], "scale_factor": ctx["scale_factor"],
                "scaling": ctx["scaling"], "summary": summary, "comparisons": pl.DataFrame(ctx["comparison_rows"]),
                "storage": storage, "reused": ctx["reused"], "validation": validation,
                "stage_times": stage_times, "interpretation": text}
    finally:
        ctx["con"].close()


def main():
    parser = argparse.ArgumentParser(description="ABC partition benchmark")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--scale", type=int, nargs="*", default=None, help="nadpisuje scale_factors z konfiguracji")
    args = parser.parse_args()
    config = load_config(args.config, scale_factors=args.scale)
    for scale in config["scale_factors"]:
        result = run_experiment(config, scale, args.root)
        print("Raport:", result["report"])
        print(result["summary"])


if __name__ == "__main__":
    main()
