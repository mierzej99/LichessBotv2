# LichessBot v2 — Tech Spec

Status: MVP treningu `policy_cnn_shallow`; dalsze fazy w planie
Data: 2026-12-09

Dokument opisuje docelową architekturę drugiej wersji bota. MVP obejmuje
`transform` i `train`; aktualny zakres jest opisany w §13. Ten plik jest źródłem
prawdy dla kolejnych faz wdrożenia.

---

## 1. Cel

Zbudować pipeline, w którym da się w powtarzalny sposób:

1. przygotować dataset z partii `angeluriot/chess_games` z Hugging Face,
2. wytrenować dowolną architekturę (CNN, transformer, ...),
3. zalogować eksperyment i model w MLflow,
4. rozegrać mecz nowego kandydata z aktualnym championem (N partii),
5. po ustawieniu pierwszego championa promować kolejnych kandydatów tylko po
   spełnieniu kryteriów areny,
6. wdrożyć championa jako silnik `homemade` na Lichessie.

Trening lokalny i na wynajmowanym klastrze GPU ma używać tego samego kodu i tego
samego, zdalnego MLflow.

---

## 2. Zamrożone decyzje

| Obszar | Decyzja |
|---|---|
| Python | 3.13 (dev/train); `requires-python = ">=3.13"` |
| Silnik Lichess | `homemade` (bez przepisywania na UCI) |
| Storage danych | brak S3/R2 — przypięta rewizja Hugging Face pobierana tylko przy braku surowego i przetworzonego pliku |
| Tracking | MLflow: lokalnie SQLite, docelowo serwer na VPS z lokalnym dyskiem artefaktów |
| Wybór ruchu | policy wybiera ruch spośród legalnych; ewentualny search jest częścią agenta |
| Architektura MVP | `policy_cnn_shallow` |
| Dataset | `FEN + indeks ruchu`, osobny Parquet na split |
| Promocja | `@champion` wskazuje dokładnie przetestowaną wersję z runu areny; pierwszy champion ustawiany jawnie |

---

## 3. Docelowa struktura repo

```
LichessBotv2/
├── pyproject.toml
├── techspec.md                     # ten dokument
├── .python-version                 # 3.13
├── configs/
│   ├── cnn_shallow.yaml            # domyślny trening policy
│   ├── transformer.yaml
│   └── arena.yaml                  # otwarcia, liczba par, próg promocji
├── data/                           # gitignore
│   ├── raw/                        # lokalne surowe dane
│   └── processed/games/            # dataset do przewidywania ruchu
├── deploy/                         # gitignore; wyeksportowany champion
├── mlruns/  mlflow.db              # gitignore; lokalny backend MLflow
├── scripts/
│   └── cluster_train.sh            # bootstrap jednorazowego boxa GPU
├── src/lichessbot/
│   ├── __main__.py                 # dispatch CLI
│   ├── _settings.py                # pydantic-settings (env, ścieżki)
│   ├── _run.py                     # tymczasowy bootstrap z szablonu
│   ├── _logger_configurator.py     # loguru (z szablonu)
│   ├── encoding.py                 # planes_v1
│   ├── games.py                    # pobieranie, transformacja i strumieniowy PolicyDataset
│   ├── moves.py                    # słownik i maska legalnych ruchów
│   ├── models/
│   │   ├── __init__.py
│   │   ├── cnn.py
│   │   └── transformer.py
│   ├── search.py                   # Agent, Player
│   ├── train.py                    # pętla, MLflow, checkpoint/resume
│   ├── arena.py                    # mecz N par + promocja
│   ├── export.py                   # registry -> deploy/
│   └── engine.py                   # MinimalEngine -> Player
└── tests/
    └── lichessbot/                 # testy jednostkowe i smoke
```

`__main__.py` obsługuje `transform` i `train`. `_run.py` to pozostałość szablonu;
CLI już z niego nie korzysta.

---

## 4. Kontrakty modułów

### 4.1 `encoding.py`

Jedno źródło prawdy dla zamiany `chess.Board` → tensor. Zakaz duplikowania logiki
w silniku, transformie czy testach.

```python
ENCODING_VERSION = '1'


def planes_v1(board: chess.Board) -> torch.Tensor: ...  # (18, 8, 8)
```

- `planes_v1` — 1:1 z obecnym `utils_scripts/fen_to_multiplane.py`
  (12 płaszczyzn figur + strona na ruchu + 4 prawa roszady + en passant).

### 4.2 `games.py`

Domyślne `transform --source games` odtwarza `moves_uci` na planszy standardowej i
zapisuje **FEN przed ruchem i indeks faktycznie zagranego ruchu** w osobnym
pliku Parquet dla każdego splitu w `games/`. Dataset to `angeluriot/chess_games` w rewizji
`54481020793f8b19c70c445f2b12ea8f39d941de`; przy braku surowego pliku pobieramy
Parquet (7,31 GB), sprawdzamy SHA-256 i zapisujemy w `data/raw/`. `train` pomija
przygotowanie przy istniejącym przetworzonym pliku.

Domyślnie bierzemy wszystkie ruchy ze wszystkich poprawnych partii, włącznie
z pierwszym ruchem. Opcjonalne `max_games` ogranicza liczbę odczytanych partii.
Split 98/1/1 jest przypisywany całej partii po hashu sekwencji ruchów; te same
pozycje z różnych partii mogą wystąpić w różnych splitach.
`PolicyDataset` czyta jedną grupę wierszy Parquet na worker, koduje pozycje i
wylicza maski legalnych ruchów. Trening deterministycznie tasuje grupy i
przykłady wewnątrz grup; `DataLoader` dostarcza batche bez ładowania całego splitu.

### 4.3 `models/`

Domyślny `policy_cnn_shallow` przyjmuje `float32 (B, 18, 8, 8)` i zwraca
`(B, 4272)` logitów. Słownik `moves.py` zawiera 4096 indeksów `skąd × dokąd`
i 176 osobnych indeksów promocji (oba kolory, osobno dla każdej figury).
Model zwraca surowe logity. Trening i przyszły bot/arena używają tej samej
maski z `python-chess` przed normalizacją; ruchom nielegalnym odpowiada
prawdopodobieństwo zero.

### 4.4 `search.py`

```python
@dataclass(frozen=True)
class Agent:
    model_ref: str  # alias MLflow, run id albo ścieżka do deploy/
    depth: int  # 1 = bez lookaheadu


class Player:
    def choose_move(self, board, depth, root_moves=None, rng=None) -> chess.Move: ...
```

- `depth == 1`: agent wybiera ruch z rozkładu nad legalnymi ruchami.
- Ten sam `Player` obsługuje arenę i silnik Lichessa.

### 4.5 `train.py`

```
lichessbot train [--config configs/cnn_shallow.yaml] [--resume RUN_ID]
```

- parametry z YAML: dataset, batch, lr, epochs, seed, device i częstotliwość checkpointów,
- cross-entropy na maskowanych logitach; metryki `train_loss`, `val_loss`,
  `top1_accuracy`, `top5_accuracy`,
- MLflow params: config, `encoding_version`, hash datasetu, `git_commit`, hash `uv.lock`,
- `config.yaml` jako artefakt, przebieg straty w zakładce metryk MLflow,
- checkpoint co N epok (`last.pt`: model + optimizer + scheduler + epoch + RNG)
  i co `checkpoint_every_batches` batchy w strumieniowym treningu policy.
  `--resume` wznawia kolejność danych, pozycję w epoce i sumę straty z checkpointu,
- rejestracja jako `chess-policy@challenger` z wersją słownika ruchów.

### 4.6 `arena.py`

```
lichessbot arena --a model=@champion,depth=1 --b model=@challenger,depth=1 --pairs 100
```

- `Agent` A vs `Agent` B; przed rozpoczęciem meczu arena rozwiązuje aliasy na
  konkretne wersje w rejestrze. Nadal można porównywać modele wskazane przez
  run id lub `deploy/`; do promocji obaj agenci muszą mieć wersje w rejestrze,
- stały zestaw otwarć, każda para grana dwa razy z zamianą kolorów,
- partia w python-chess, reguły remisu, `max_plies` → adjudykacja jako remis,
- statystyki: W/L/D, score, ΔElo, przedział ufności liczony na parach, wynik po kolorach,
- MLflow: parent run `kind=arena`, identyfikatory modeli (w tym wersje w rejestrze),
  głębokości obu agentów, metryki, wyniki poszczególnych par i PGN-y,
- `--workers K` (multiprocessing),
- `promote --arena-run RUN_ID` korzysta z zapisanego wyniku meczu i stosuje reguły
  z §7.

### 4.7 `export.py` / `engine.py`

- `export` pobiera `chess-policy@champion` i zapisuje `deploy/model.pt` (state_dict) + `deploy/config.json`
  z typem modelu, kodowaniem i parametrami agenta.
- `engine.py` implementuje `CNNEngine(MinimalEngine)`; ładuje `deploy/`, buduje
  `Player` i deleguje `search()`.
- `config/homemade.py` w obrazie bota pozostaje cienkim shimem importującym klasę
  z pakietu (zgodnie z tym, jak lichess-bot ładuje silniki homemade).
- Bot nie potrzebuje MLflow w runtime.

---

## 5. Pipeline danych

```
Hugging Face (moves_uci) ──transform──> games/{train,val,test}.parquet (FEN, move)
                                               │
                                 PolicyDataset + encoding + maska
                                               │
                                         batch tensors
```

- Transform nie zależy od architektury — jeden plik obsługuje CNN i transformera.
- Nowa architektura nie wymaga ponownego transformu danych.

---

## 6. MLflow

### Lokalnie

- `mlflow.set_tracking_uri("sqlite:///mlflow.db")`, artefakty w `mlruns/`.
- Eksperymenty: `chess-policy` (trening), `chess-arena` (planowane mecze).

### Docelowo (VPS)

```bash
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:////mlflow/mlflow.db \
  --artifacts-destination /mlflow/artifacts --serve-artifacts
```

- Klient (lokalny i klaster) ustawia tylko `MLFLOW_TRACKING_URI=http://vps:5000`.
- Brak S3: artefakty leżą na dysku VPS i są serwowane przez MLflow.

### Rejestr

- model: `chess-policy`,
- aliasy: `@challenger` (po treningu), `@champion` (po jawnej inicjalizacji
  lub promocji na podstawie runu areny),
- tag `deployed_depth` opisuje, z jaką głębokością searcha champion jest wdrożony,
- brak hardkodowanych `models:/.../2`.

---

## 7. Arena i promocja

- Porównujemy **agentów** `(model_ref, depth)`; pierwsza arena używa `depth=1`.
- Sprawiedliwość: stałe otwarcia, zamiana kolorów, ten sam seed, stała głębokość.
- Score kandydata to `(wygrane + 0,5 × remisy) / partie`. Przedział ufności
  dla score liczymy bootstrapem całych par otwarć: obie partie z zamianą kolorów
  pozostają razem. Poziom ufności jest parametrem `arena.yaml`.
- PGN-y i statystyki trafiają do MLflow jako artefakty runu. Promocja wymaga
  co najmniej `min_pairs` ukończonych par, score co najmniej `min_score` oraz
  dolnej granicy przedziału ufności powyżej 50%.
- `promote` sprawdza, czy wersja i głębokość championa z runu odpowiadają aktualnemu
  `@champion` i `deployed_depth`. Jeśli się zmieniły, potrzebny jest nowy mecz.
  Promocja ustawia alias na zapisaną wersję kandydata i zapisuje przetestowaną
  głębokość w `deployed_depth`. Aktualny alias `@challenger` nie wpływa na wybór
  wersji do promocji.
- Pierwszego championa ustawia się jawnie przez
  `promote --bootstrap-version VERSION --depth DEPTH`, tylko gdy `@champion`
  jeszcze nie istnieje. Wybrana wersja i głębokość tworzą punkt odniesienia
  dla kolejnych meczów.

---

## 8. Klaster GPU i VPS

### Klaster (bez S3)

`scripts/cluster_train.sh`:

1. `git clone` + `git checkout <commit>`,
2. `uv sync --frozen`,
3. `uv run lichessbot train --config ... [--resume ...]`; w trybie policy
   pobranie i transformacja następują w razie braku przetworzonych danych.

- Wymagane env: `MLFLOW_TRACKING_URI`, `REPO`, `COMMIT`, `CONFIG`,
  opcjonalnie `RESUME`.
- Wyniki lecą od razu do MLflow; po zakończeniu box można skasować.
- Przy wielokrotnym treningu warto udostępnić gotowy Parquet, żeby nie pobierać
  całego surowego pliku na każdy nowy klaster.
- Checkpoint/resume obowiązkowy przy rozliczaniu za godziny.

### VPS (bot)

- MLflow server + bot w Dockerze na tym samym hoście.
- Bot ładuje model raz przy starcie z `deploy/` (albo z aliasu, jeśli jest sieć).
- Obraz bota: base `ghcr.io/lichess-bot-devs/lichess-bot` + `torch` + pakiet
  `lichessbot` + `deploy/`. Patrz ryzyko nr 1.

---

## 9. CLI (docelowo)

| Komenda | Opis |
|---|---|
| `lichessbot transform` | partie → katalog `games/` z plikami Parquet i metadanymi |
| `lichessbot train` | trening wg YAML, MLflow, rejestracja `@challenger` |
| `lichessbot arena` | mecz dwóch agentów, statystyki, PGN-y |
| `lichessbot promote` | ustawienie pierwszego `@champion` lub promocja wskazanej wersji na podstawie runu areny |
| `lichessbot export` | `@champion` → `deploy/model.pt` + `config.json` |
| `lichessbot fetch` | pobranie modelu z rejestru (opcjonalnie) |

---

## 10. Testy i CI

- `pytest` z pokryciem `--cov src` (próg 99% z szablonu),
- test modelu: kształt logitów i brak NaN,
- test zgodności `planes_v1` z obecnym `board_to_planes` na 100 FEN-ach,
- test strumieniowego odczytu, maski i wznowienia na syntetycznych partiach,
- smoke areny: dwa losowe modele, 2 partie,
- test promocji: inicjalizacja pierwszego championa, progi, przesunięcie
  `@challenger` po meczu i odrzucenie wyniku po zmianie championa,
- CI: Python 3.13, `UV_TORCH_BACKEND=cpu uv sync --group dev`, `ruff`, `flake8`,
  `mypy`, `pytest -m "not slow"`.

---

## 11. Fazy wdrożenia

| Faza | Zakres | Kryterium akceptacji |
|---|---|---|
| 0 | rename pakietu, pyproject, Python 3.13, CI, gitignore | `uv run lichessbot` + `pytest` zielone |
| 1 | `encoding.py` + testy zgodności z obecnym kodem | identyczne tensory na 100 FEN-ach |
| 2 | CNN policy | model zwraca logity dla słownika ruchów |
| 3 | transformacja partii i strumieniowy odczyt | katalog `games/` z trzema splitami |
| 4 | `train.py`: pętla + MLflow + checkpoint/resume | lokalny run, model jako `@challenger` |
| 5 | `search.py` + `arena.py` + promocja | inicjalizacja championa, mecz z zapisanymi wersjami i PGN-ami, promocja na podstawie runu |
| 6 | `export.py` + `engine.py` + Docker | bot gra partię na Lichessie |
| 7 (opc.) | cache encodingów, SPRT | — |

**Definition of Done v2-alpha:** transform → trening CNN → arena
na 100 parach → promocja → export → bot online.

---

## 12. Ryzyka i pułapki

1. **Python obrazu bota** — base image lichess-bot może mieć Pythona < 3.13.
   Dlatego pakiet może wymagać `>=3.11`, mimo że dev/train działa na 3.13.
   Alternatywa: własny obraz z `python:3.13-slim` i pinem wersji lichess-bot.
2. **Train/serve skew** — wspólne `encoding.py` i `moves.py`.
3. **Wydajność** — FEN → tensor na CPU może ograniczać GPU; `num_workers`,
   `pin_memory`; opcjonalny cache planes w fazie 7.
4. **Powtórki otwarć** — zawsze para z zamianą kolorów, inaczej wynik obciążony.
5. **Preemption** — checkpoint/resume od fazy 4.
6. **Rozmiar datasetu partii** — 7,31 GB surowego Parquet; pełny transform
   wymaga czasu i miejsca na wynik. Test lokalny może ograniczyć liczbę partii.

---

## 13. Stan MVP

- Pakiet przemianowany `my_project` → `lichessbot` (źródła i testy).
- `pyproject.toml`: nazwa, opis, URL-e, `requires-python`, skrypt `lichessbot`,
  ścieżki hatch/deptry.
- `.python-version` = 3.13; CI i `ruff` target = 3.13.
- `.gitignore`: `data/`, `deploy/`, `mlruns/`, `mlflow.db`, `*.pth`.
- Ścieżka to Hugging Face → `games/` → trening `policy_cnn_shallow`
  → `chess-policy@challenger`. Trening zapisuje checkpointy i obsługuje `--resume`.
- `planes_v1` ma testy kolejności kanałów, współrzędnych, roszady i en passant.
  Porównanie 1:1 czeka na skrypt referencyjny z v1, którego nie ma w tym repo.
- Pozostałe modele, arena i wdrożenie bota są kolejnymi etapami.
  Przykład lokalnego uruchomienia jest w [README.md](README.md).

---

## 14. Otwarte pytania

1. Docelowy obraz bota: pozostać na base image lichess-bot (i `requires-python >=3.11`)
   czy przejść na własny `python:3.13-slim`?
2. Domyślne wartości `min_pairs`, `min_score` i poziomu ufności oraz wybór pierwszego championa.
3. Szczegóły tokenizacji planowanego transformera.
