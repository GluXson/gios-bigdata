"""Cache kosztownych wyników (modele, prognozy poza próbą) na dysku.

Wynik jest zapisywany w reports/cache pod nazwą z hashem konfiguracji (zbiór, cechy, etapy uczenia,
ziarno), więc zmiana dowolnego z tych elementów buduje wynik od nowa, a niezmieniona konfiguracja
wczytuje go z dysku zamiast uczyć model jeszcze raz.

Artefakty (save_artifact, load_artifact) to wyniki pod stałą nazwą, które jeden notebook zapisuje,
a kolejne wczytują, np. modele Iteracji 2 z notebooka 10 używane w notebookach 11 i 12.
"""
import hashlib
import json
import re
from pathlib import Path

import joblib

try:
    from .pipeline_config import ROOT
except ImportError:
    from pipeline_config import ROOT


CACHE_DIR = ROOT / "reports" / "cache"


def fingerprint(frame):
    """Skrót wszystkich wierszy ramki polars do klucza cache: zmiana dowolnej wartości lub kolejności daje inny skrót.

    Skrót jest stabilny w obrębie jednej wersji polars; po aktualizacji polars wynik zostanie po prostu nauczony od nowa.
    """
    return hashlib.sha256(frame.hash_rows().to_numpy().tobytes()).hexdigest()


def cache_key(parts):
    text = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def cache_path(name, parts, directory=None):
    safe = re.sub(r"[^0-9A-Za-z_.-]+", "_", name)
    return Path(directory or CACHE_DIR) / f"{safe}-{cache_key(parts)}.joblib"


def cached(name, parts, builder, enabled=True, directory=None):
    """Zwraca wynik builder() albo wczytuje go z dysku; drugi element wyniku mówi, czy pochodzi z cache."""
    path = cache_path(name, parts, directory)
    if enabled and path.is_file():
        return joblib.load(path), True
    value = builder()
    if enabled:
        _dump(value, path)
    return value, False


def _dump(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    try:
        joblib.dump(value, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def artifact_path(name, directory=None):
    safe = re.sub(r"[^0-9A-Za-z_.-]+", "_", name)
    return Path(directory or CACHE_DIR) / f"{safe}.joblib"


def save_artifact(name, value, directory=None):
    """Zapisuje wynik pod stałą nazwą (nadpisuje poprzedni); zwraca ścieżkę."""
    path = artifact_path(name, directory)
    _dump(value, path)
    return path


def load_artifact(name, directory=None):
    """Wczytuje wynik zapisany przez save_artifact."""
    path = artifact_path(name, directory)
    if not path.is_file():
        raise FileNotFoundError(f"Brak {path.name} w {path.parent}. Najpierw uruchom notebook, który go zapisuje.")
    return joblib.load(path)


def clear(directory=None):
    """Usuwa wszystkie pliki cache; zwraca ich liczbę."""
    removed = 0
    for path in Path(directory or CACHE_DIR).glob("*.joblib"):
        path.unlink()
        removed += 1
    return removed
