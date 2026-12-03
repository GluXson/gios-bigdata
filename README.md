# GIOŚ — projekt Big Data

Potok pomiarów jakości powietrza GIOŚ i godzinowej pogody Open-Meteo dla **2023–2025**. Cel: analiza i model godzinowego PM2.5. Zasady projektu: prostota, intuicyjność, KISS/YAGNI i jawne reguły przetwarzania.

## Uruchomienie

Korzystaj z istniejącego środowiska `.venv` i jego kernela w Jupyter. Notebooki nie instalują bibliotek. Zależności są w `requirements.txt`; ich instalację lub zmianę wykonuj we własnym terminalu.

```powershell
.venv\Scripts\python.exe -m jupyterlab
```

Wykonuj notebooki w kolejności:

1. `01_raw_import.ipynb` — pobiera archiwa GIOŚ i pogodę. Pogoda jest pobierana z limitem tempa (patrz niżej); przerwane pobieranie wznawia się ponownym uruchomieniem.
2. `02_bronze_gios.ipynb` — konwertuje wszystkie roczniki do Parquet.
3. `03_bronze_openmeteo.ipynb` — konwertuje pogodę.
4. `04_profilowanie.ipynb` — profiluje cały zakres w DuckDB. Zachowane opisy historycznych obserwacji 2024 są oznaczone, a aktualne wyniki pochodzą z zapytań.
5. `05_silver.ipynb` — czyści pomiary i pogodę.
6. `06_inz_cech.ipynb` — łączy dane i liczy cechy ciągle przez trzy lata; zapisuje też pokrycie i wycinek dla benchmarku.
7. `07_partycjonowanie_benchmark.ipynb` — niezależny eksperyment na wycinku 2024.
8. `08_gold.ipynb` — warstwa Gold: próbka DuckDB i podział czasowy 80/20 (bloki kwartalne z embargo).
9. `09_model_bazowy.ipynb` — punkty odniesienia i **Iteracja 1** (model bazowy).
10. `10_model_zmiany.ipynb` — **Iteracja 2** (model ulepszony), ablacja, strojenie i tabela Iteracja 1 vs 2; zapisuje artefakt `iteracja2` dla notebooków 11–13.
11. `11_test_porownania.ipynb` — testy uzupełniające Iterację 2: horyzont, funkcja straty i wagi, baza z trzech dób.
12. `12_test_symulacja.ipynb` — symulator prognozy 24 h na Iteracji 2.
13. `13_ewaluacja_chronologiczna.ipynb` — wszystkie modele jeden pod drugim w ocenie chronologicznej 2025 oraz eksperymenty na Iteracji 2. Wymaga danych ERA5 (sekcja „Ocena chronologiczna i ERA5”).

Sam potok bez profilowania i benchmarku można wykonać z katalogu projektu:

```powershell
.venv\Scripts\python.exe -m scripts.download_raw
.venv\Scripts\python.exe -m scripts.download_openmeteo
.venv\Scripts\python.exe -m scripts.bronze_gios
.venv\Scripts\python.exe -m scripts.bronze_openmeteo
.venv\Scripts\python.exe -m scripts.silver_clean
.venv\Scripts\python.exe -m scripts.silver_features
```

Benchmark z wiersza poleceń (parametry z `config/partition_benchmark.json`):

```powershell
.venv\Scripts\python.exe -m scripts.partition_benchmark
.venv\Scripts\python.exe -m scripts.partition_benchmark --scale 1
```

Testy bez instalowania zależności:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Konfiguracja i pliki

`config/sources.json` jest jedyną listą lat i adresów archiwów. `scripts/pipeline_config.py` wylicza zakres i wspólne ścieżki oraz zawiera jawne korekty kodów stacji i uzupełnienie metadanych. `config/partition_benchmark.json` zawiera wszystkie parametry benchmarku (patrz sekcja Benchmark). Kalendarz świąt w `silver_features.py` obejmuje zakres projektu 2023–2025 oraz lokalny Nowy Rok 2026; rozszerzenie projektu poza ten zakres wymaga jego aktualizacji.

| Warstwa   | Pliki                                                                                                                                              |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| RAW       | `data/raw/<rok>/pomiary_<rok>.zip`, `data/raw/stacje/metadane_stacji.xlsx`, `data/raw/openmeteo/<rok>/<stacja>.json`                               |
| BRONZE    | `data/bronze/pomiary_2023_2025.parquet`, `openmeteo_2023_2025.parquet`, `stacje.parquet`, `stanowiska.parquet`; pomocniczo roczne Parquet pomiarów |
| SILVER    | `data/silver/pomiary_2023_2025.parquet`, `openmeteo_2023_2025.parquet`, `pm25_pogoda_2023_2025.parquet`                                            |
| Pokrycie  | `data/silver/pokrycie_2023_2025.csv`: stacja, rok UTC, godziny siatki, dostępne oczyszczone pomiary PM2.5 i procent pokrycia                       |
| Benchmark | `data/silver/pm25_pogoda_2024.parquet` — wycinek gotowych cech z pełnego zakresu                                                                   |

Pliki danych są poza Gitem. Pobieranie zachowuje oryginały z URL, datą pobrania, rozmiarem i SHA-256. Poprawne istniejące pliki są wykorzystywane ponownie. Pogoda jest sprawdzana również pod kątem pełnej, uporządkowanej siatki godzin roku, w tym 29 lutego.

### Pobieranie pogody

Open-Meteo ogranicza darmowe API liczbą wywołań, przy czym waga zapytania rośnie z liczbą dni i zmiennych. Zamiast stałej pauzy `download_openmeteo` używa limitera wagi z oknami minutowym, godzinowym i dobowym oraz marginesem poniżej limitów serwisu. Gdy budżet się wyczerpie, a oczekiwanie przekroczyłoby 15 minut, albo serwer odpowie 429, pobieranie zatrzymuje się z komunikatem (`RateLimited`). Pobrane pliki zostają, więc ponowne uruchomienie dokończy resztę. Limiter działa tylko w obrębie jednego uruchomienia; zużycie z wcześniejszych przebiegów wykrywa dopiero odpowiedź 429.

## Jawne reguły i ograniczenia

- Zbiór stacji jest sumą stacji PM2.5 ze wszystkich roczników, nie częścią wspólną. Dla każdej lokalizacji pobieramy pełną pogodę 2023–2025. Pogoda sprzed uruchomienia stacji jest reanalizą dla lokalizacji, nie pomiarem działającej stacji.
- Brak PM2.5 pozostaje NULL, również gdy stacja nie występuje w całym roczniku. Raport pokrycia nie utożsamia braku pomiaru z zerowym stężeniem.
- Kluczem cech jest `(kod_stacji, data_czas_utc)`. Pełna siatka zawiera 26 304 godziny na stację. Lagi i okna przechodzą przez granice lat; braki godzin nie są skracane.
- GIOŚ jest w CET, a projekt interpretuje znacznik godzinowy jako koniec okresu: przesunięcie −2 h daje początek godziny UTC. Założenie o końcu okresu wynika z danych. Pierwsza godzina GIOŚ 2023 trafia do 2022-12-31 23:00 UTC i pozostaje poza siatką analizy. Nie pobieramy 2026, więc końcówka 2025 UTC może nie mieć pomiaru PM2.5.
- Bronze zachowuje ułamki sekund. Godzinowe arkusze 2025 mają narastający dryf poniżej minuty (do około 44 s). Silver wyrównuje je do początku godziny przed czyszczeniem i złączeniem. Przesunięcie obejmujące minuty zatrzymuje przetwarzanie zamiast cicho poprawiać dane.
- Import obsługuje dodatkowy wiersz nagłówka NO2 2023. Depozycja jest pomijana we wszystkich latach ze względu na inny format i wielkość fizyczną.
- Kody `SlGoczaUzdro` i `SlRaciborzWP` są łączone z odpowiednikami `MOB` ze słownika; dotychczasowe korekty Brzegu i Szczecina pozostają. Stacja `DsDusznSportMOB` ma osobne uzupełnienie współrzędnych i typów z [karty GIOŚ](https://powietrze.gios.gov.pl/pjp/current/station_details/info/10093); nie utożsamiamy jej ze starszą `DsDusznikMOB`. Uzupełnienie jest stosowane jawnie przy pobieraniu pogody i budowaniu cech, bez zmiany surowego XLSX.
- Metadane są jednym snapshotem, nie historycznym słownikiem dla każdego roku. Zmiany lokalizacji i typu stacji wymagają osobnej oceny.
- Czyszczenie zachowuje reguły projektu: brak pomiaru, duplikat, wartości ujemne, zero pyłu, stałe PM2.5 przez co najmniej 12 godzin i izolowane skoki ponad 50. Luka czasowa przerywa ciąg; filtr może usuwać również rzeczywiste epizody.
- Kalendarz jest lokalny (Europe/Warsaw), oś czasu UTC. [Wigilia jest dniem wolnym od pracy od 2025](https://www.pip.gov.pl/dla-pracodawcow/pytania-i-odpowiedzi/wigilia-dniem-wolnym-od-pracy) (od 1 lutego 2025 r.).

## Benchmark

Benchmark pozostaje niezależny od analizy trzech lat. Czyta wycinek 2024, przygotowany **po** obliczeniu cech z historią grudnia 2023. Wycinek obejmuje sumę stacji z projektu, także z brakującymi pomiarami w 2024. Skalowanie (domyślnie ×1 i ×10) kopiuje rekordy pod nowymi identyfikatorami stacji (sufiks `_copyNNN`); nie dodaje lat ani nowych wartości. Zwiększenie liczby stacji nie jest równoważne wydłużeniu ich historii.

Porównuje A: płaski Parquet, B: K grup stacji, C: 3K grup stacji. Warianty mają wspólny writer PyArrow, kompresję Snappy i ustawienia grup wierszy. B i C czytane są przez glob `station_group=*/*.parquet`, więc listowanie plików wchodzi w czas zapytania — to realny koszt większej liczby partycji. Scenariusze: losowe podzbiory 8 i 32 stacji (te same stacje dla A, B i C) oraz kontrola „wszystkie stacje”. Mierzy DuckDB `execute + fetchall`, bez przygotowania danych; kolejność pomiarów jest losowana, a cache systemu nie jest czyszczony. Tryb walidacji `quick` sprawdza schemat i liczby wierszy, `full` również zgodność wszystkich wartości i kluczy. Wyniki zapytań A/B/C są porównywane poza pomiarem czasu.

Wszystkie parametry (skale, liczba grup, scenariusze, powtórzenia, rozgrzewki, wątki, rozmiar grup wierszy, statystyki, ziarno, próg małej różnicy, limit pamięci, walidacja, ponowne użycie danych, wykresy oraz nazwy kolumn) są w `config/partition_benchmark.json`; w notebooku można je nadpisać w `OVERRIDES`. Nieznany klucz w pliku zatrzymuje przebieg.

Przygotowane dane są zapamiętywane w `data/benchmark_cache/` (klucz z receptury i SHA-256 źródła) i używane ponownie, dopóki konfiguracja zapisu i źródło się nie zmienią. Dane bez cache trafiają do `data/benchmark/`, raporty do `reports/partition_benchmark/`. Raport zawiera CSV z czasami i porównaniami, krótką interpretację (`interpretation.md`) i dwa wykresy słupkowe: średni czas z SD oraz zysk czasu B i C względem A z procentami. Benchmark nie publikuje danych dla dalszej analizy. Stare katalogi partycji 2024 nie są źródłem dla gold.

## Dalsza analiza i model

Czytaj `data/silver/pm25_pogoda_2023_2025.parquet`. Nie przeliczaj lagów po usunięciu braków lub próbkowaniu. W gold wybierz horyzont i cechy, obsługę braków oraz podział czasowy. Dla prognozy 24 h wyklucz lagi 1–3 h i okna kończące się na t−1. Pogoda jest reanalizą, nie prognozą dostępną w chwili predykcji.

### Ocena chronologiczna i ERA5

`notebooks/13_ewaluacja_chronologiczna.ipynb` (logika w `scripts/ocena_chronologiczna.py`) ocenia punkty odniesienia, Iterację 1, Iterację 2 i eksperymenty chronologicznie: cztery początki prognozy (originy) w 2025, trening na próbce Gold z etykietami sprzed `origin − 24 h`, test na wszystkich godzinach kwartału. Test Gold z losowych bloków zostaje jako druga kolumna. Notebook wymaga artefaktu `iteracja2` z notebooka 10 i dodatkowych zmiennych ERA5, pobieranych osobno od podstawowej pogody (ten sam limiter Open-Meteo):

```powershell
.venv\Scripts\python.exe -m scripts.download_openmeteo era5
.venv\Scripts\python.exe -m scripts.bronze_openmeteo era5
```

Pliki trafiają do `data/raw/openmeteo_era5/<rok>/<stacja>.json` i `data/bronze/openmeteo_era5_2023_2025.parquet`. Model jest podany jawnie (`models=era5`), bo `boundary_layer_height` nie istnieje w domyślnym `best_match`; w archiwum Open-Meteo brakuje tej zmiennej dla I półrocza 2024.

### Iteracje i eksperymenty

**Iteracja** to przyjęta wersja modelu, a **eksperyment** to jedna zmiana sprawdzona względem aktualnej iteracji, która może zostać odrzucona. Punkty odniesienia (średnia z treningu, persystencja 24 h) nie są iteracjami. MAE w µg/m³; „chron.” to ocena chronologiczna 2025 z notebooka 13.

| Id | Zmiana | Względem | MAE test Gold | MAE chron. | Decyzja |
|---|---|---|---|---|---|
| Iteracja 1 | model bezpośredni, 29 cech Gold | persystencja (6,82 / 7,67) | 4,56 | 5,74 | przyjęta (model bazowy) |
| Iteracja 2 | model zmiany: cel = stosunek do ostatniej doby, 53 cechy, strojenie | Iteracja 1 | 4,48 | 5,44 | przyjęta (model ulepszony, symulator) |
| E1 | strata L1 (`absolute_error`) | Iteracja 2 | 4,37 | 5,30 | poprawa MAE −2,6%, RMSE rośnie |
| E2 | 6 zmiennych ERA5 | Iteracja 2 | 4,37 | 5,34 | poprawa MAE −1,9% |
| E3 | E1 + E2 | Iteracja 2 | 4,29 | 5,19 | kandydat na Iterację 3 (−4,7%); symulator zostaje na Iteracji 2 |

Wcześniejsza linia modelu bezpośredniego (commit `42a1ace`, zastąpiona w `f91442f`) doszła od 8 cech (MAE Gold 5,89) do 4,40 przez kolejne cechy, strojenie, okna PM2.5, kod stacji i stagnację. Na niej sprawdzono też chronologicznie stratę L1, sąsiednie stacje i ERA5 (MAE 5,60 → 5,13). Sąsiednie stacje weszły do Iteracji 2, a L1 i ERA5 to eksperymenty E1–E2.

Źródła: [GIOŚ — Bank danych pomiarowych](https://powietrze.gios.gov.pl/pjp/archives), [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), licencja pogody CC BY 4.0.
