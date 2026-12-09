# LichessBot v2 — Tech Spec

Status: szkic / szkielet projektu
Data: 2026-12-09

Dokument opisuje docelową architekturę drugiej wersji bota. Kod jeszcze nie istnieje —
w repo znajduje się wyłącznie struktura katalogów i pliki placeholder z opisem
odpowiedzialności. Ten plik jest źródłem prawdy dla kolejnych faz wdrożenia.

---

## 1. Cel

Zbudować pipeline, w którym da się w powtarzalny sposób:

1. przygotować dataset z surowych danych (Kaggle),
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
| Storage danych | brak S3/R2 — przypięta wersja datasetu pobierana z Kaggle przy każdym uruchomieniu |
| Tracking | MLflow: lokalnie SQLite, docelowo serwer na VPS z lokalnym dyskiem artefaktów |
| Search | minimax jest częścią **Agenta**, nie sieci neuronowej |
| Architektury | CNN i transformer za jednym kontraktem value-network |
| Dataset | model-agnostic: `FEN + cp + split`; kodowanie na bieżąco w `Dataset` |
| Promocja | `@champion` wskazuje dokładnie przetestowaną wersję z runu areny; pierwszy champion ustawiany jawnie |

---

## 3. Docelowa struktura repo

```
LichessBotv2/
├── pyproject.toml
├── techspec.md                     # ten dokument
├── .python-version                 # 3.13
├── configs/
│   ├── cnn_shallow.yaml            # konfiguracja treningu
│   ├── transformer.yaml
│   ├── evaluations.yaml            # wersja Kaggle i format ocen źródłowych
│   └── arena.yaml                  # otwarcia, liczba par, próg promocji
├── data/                           # gitignore
│   ├── raw/                        # surowe dane z Kaggle
│   └── processed/dataset.parquet   # wynik transform
├── deploy/                         # gitignore; wyeksportowany champion
├── mlruns/  mlflow.db              # gitignore; lokalny backend MLflow
├── scripts/
│   └── cluster_train.sh            # bootstrap jednorazowego boxa GPU
├── src/lichessbot/
│   ├── __main__.py                 # dispatch CLI
│   ├── _settings.py                # pydantic-settings (env, ścieżki)
│   ├── _run.py                     # tymczasowy bootstrap z szablonu
│   ├── _logger_configurator.py     # loguru (z szablonu)
│   ├── encoding.py                 # planes_v1, tokens_v1
│   ├── data.py                     # transform + ChessDataset
│   ├── models/
│   │   ├── __init__.py             # MODELS, build_model()
│   │   ├── cnn.py
│   │   └── transformer.py
│   ├── search.py                   # Agent, Player, minimax
│   ├── train.py                    # pętla, MLflow, checkpoint/resume
│   ├── arena.py                    # mecz N par + promocja
│   ├── export.py                   # registry -> deploy/
│   └── engine.py                   # MinimalEngine -> Player
└── tests/
    └── lichessbot/                 # testy jednostkowe i smoke
```

Pliki `*.py` poza `_settings.py`, `_run.py`, `_logger_configurator.py` są na tym etapie
puste (tylko docstring). `_run.py` to pozostałość szablonu i zostanie zastąpiony
dispatchererem CLI w fazie 0/4.

---

## 4. Kontrakty modułów

### 4.1 `encoding.py`

Jedno źródło prawdy dla zamiany `chess.Board` → tensor. Zakaz duplikowania logiki
w silniku, transformie czy testach.

```python
ENCODING_VERSION = '1'

ENCODINGS = {
    'planes_v1': planes_v1,
    'tokens_v1': tokens_v1,
}


def planes_v1(board: chess.Board) -> torch.Tensor: ...  # (18, 8, 8)
def tokens_v1(board: chess.Board) -> torch.Tensor: ...  # (T, D), T = 65
```

- `planes_v1` — 1:1 z obecnym `utils_scripts/fen_to_multiplane.py`
  (12 płaszczyzn figur + strona na ruchu + 4 prawa roszady + en passant).
- `tokens_v1` — 64 tokeny pól + token „strona na ruchu”; szczegóły tokenizacji
  ustalane w fazie 2.
- Każdy model deklaruje `encoding_name`. `Dataset`, `Player` i `engine` biorą
  encoder z tej deklaracji.

### 4.2 `data.py`

**`transform`** — model-agnostic, uruchamiany raz na maszynę:

```
lichessbot transform --source evaluations --source-config configs/evaluations.yaml \
    --input data/raw/chessData.csv --out data/processed
```

- czytanie chunkami (pandas/pyarrow), walidacja `chess.Board(fen)`,
- `configs/evaluations.yaml` określa slug i przypiętą wersję datasetu Kaggle, wejściową
  jednostkę (`cp` lub pionki) oraz perspektywę ocen (białe, czarne lub strona na ruchu),
- `transform` odrzuca konfigurację z brakującymi wartościami lub nieobsługiwaną
  jednostką albo perspektywą,
- parser `Evaluation` normalizuje oceny liczbowe do `cp` z perspektywy białych
  (1 pionek = 100 cp); zapis mata (`mate in N`, `#N`, `#-N`) mapuje na `+10000` cp
  przy wygranej białych i `-10000` cp przy wygranej czarnych,
- wynik: `dataset.parquet` (`fen: string`, `cp: float32`, `split: int8`),
- `dataset_info.json`: slug i wersja źródła, hash pliku wejściowego i wynikowego,
  wejściowa jednostka i perspektywa, liczba wierszy, statystyki, licznik odrzuceń,
  wersja encodingu,
- deterministyczny split po hashu FEN (np. 98/1/1).

**`ChessDataset`** — ładuje parquet, w `__getitem__` robi `encode(Board(fen))`.
Etykiety pozostają w `cp` z perspektywy białych; opcjonalne `tanh`/`clip` stosuje
wyłącznie pętla treningowa przy liczeniu straty (§4.5).

### 4.3 `models/`

```python
class ValueNet(Protocol):
    encoding: str

    def forward(self, x: torch.Tensor) -> torch.Tensor: ...  # (B,), cp, white POV


MODELS = {
    'cnn_shallow': ChessCNNShallow,
    'cnn_deep': ChessCNNDeep,
    'transformer': ChessTransformer,
}


def build_model(name: str, **kwargs) -> torch.nn.Module: ...
```

- `cnn.py` — trzy klasy z obecnego repo, `encoding = "planes_v1"`.
- `transformer.py` — `encoding = "tokens_v1"`, value head.
- Nowa architektura = nowy plik + wpis w `MODELS` + YAML. Bez zmian w `train.py`,
  `arena.py` ani `engine.py`.

### 4.4 `search.py`

```python
@dataclass(frozen=True)
class Agent:
    model_ref: str  # alias MLflow, run id albo ścieżka do deploy/
    depth: int  # 1 = bez lookaheadu, >=2 = alpha-beta


class Player:
    def score(self, boards: list[chess.Board]) -> torch.Tensor: ...  # (B,), cp, white POV
    def choose_move(self, board, depth, root_moves=None, rng=None) -> chess.Move: ...
```

- `depth == 1`: ocena pozycji po każdym legalnym ruchu (odpowiednik obecnego
  `_score_moves`).
- `depth >= 2`: alpha-beta z batchingiem i terminalami (`±1e6`, perspektywa białych).
- Na każdej głębokości białe maksymalizują ocenę, a czarne ją minimalizują.
- Ten sam `Player` obsługuje arenę i silnik Lichessa.

### 4.5 `train.py`

```
lichessbot train --config configs/cnn_shallow.yaml [--resume RUN_ID]
```

- parametry z YAML: model, dataset, target, batch, lr, epochs, seed, device,
  checkpoint_every,
- jeśli konfiguracja przewiduje `tanh` lub `clip`, tę samą transformację stosuje
  się do predykcji i etykiet przy liczeniu `train_loss` i `val_loss`;
  `ValueNet.forward()` nadal zwraca `cp` z perspektywy białych,
- MLflow params: config, `encoding_version`, hash datasetu, `git_commit`, hash `uv.lock`,
- metryki: `train_loss`, `val_loss`, `val_mae_cp`, `sign_accuracy`;
  `val_mae_cp` liczone przed transformacją,
- artefakty: `config.yaml`, wykres loss,
- checkpoint co N epok (`last.pt`: model + optimizer + scheduler + epoch + RNG),
  `--resume` kontynuuje po wywłaszczeniu na klastrze,
- rejestracja modelu jako `chess-value` i alias `@challenger`.

### 4.6 `arena.py`

```
lichessbot arena --a model=@champion,depth=1 --b model=@challenger,depth=3 --pairs 100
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

- `export` pobiera `models:/chess-value@champion` i zapisuje `deploy/model.pt`
  (state_dict) + `deploy/config.json` (`model`, `encoding`, `depth`).
- `engine.py` implementuje `CNNEngine(MinimalEngine)`; ładuje `deploy/`, buduje
  `Player` i deleguje `search()`.
- `config/homemade.py` w obrazie bota pozostaje cienkim shimem importującym klasę
  z pakietu (zgodnie z tym, jak lichess-bot ładuje silniki homemade).
- Bot nie potrzebuje MLflow w runtime.

---

## 5. Pipeline danych

```
Kaggle CSV ──transform──> dataset.parquet (FEN, cp, split)
                                   │
                          ChessDataset + encoding(model)
                                   │
                                batch tensors
```

- Transform nie zależy od architektury — jeden plik obsługuje CNN i transformera.
- Nowa architektura nie wymaga ponownego transformu danych.
- Docelowo (opcjonalnie) tryb `--source games` (`moves_uci`) pod policy head.

---

## 6. MLflow

### Lokalnie

- `mlflow.set_tracking_uri("sqlite:///mlflow.db")`, artefakty w `mlruns/`.
- Eksperymenty: `chess-value` (trening), `chess-arena` (mecze).

### Docelowo (VPS)

```bash
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:////mlflow/mlflow.db \
  --artifacts-destination /mlflow/artifacts --serve-artifacts
```

- Klient (lokalny i klaster) ustawia tylko `MLFLOW_TRACKING_URI=http://vps:5000`.
- Brak S3: artefakty leżą na dysku VPS i są serwowane przez MLflow.

### Rejestr

- model: `chess-value`,
- aliasy: `@challenger` (po treningu), `@champion` (po jawnej inicjalizacji
  lub promocji na podstawie runu areny),
- tag `deployed_depth` opisuje, z jaką głębokością searcha champion jest wdrożony,
- brak hardkodowanych `models:/.../2`.

---

## 7. Arena i promocja

- Porównujemy **agentów** `(model_ref, depth)`, nie same sieci. Dzięki temu można
  zagrać ten sam model z minimaxem i bez (`depth=1` vs `depth=3`).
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
3. pobranie przez `kagglehub` wersji wskazanej w `configs/evaluations.yaml` do `data/raw/`,
4. `uv run lichessbot transform --source evaluations --source-config configs/evaluations.yaml ...`,
5. `uv run lichessbot train --config ... [--resume ...]`.

- Wymagane env: `MLFLOW_TRACKING_URI`, `KAGGLE_USERNAME`, `KAGGLE_KEY`,
  `REPO`, `COMMIT`, `CONFIG`, opcjonalnie `RESUME`.
- Wyniki lecą od razu do MLflow; po zakończeniu box można skasować.
- Transform ~10 min przy 12.9M pozycji. Jeśli to boli: jednorazowy upload
  `dataset.parquet` jako artefakt MLflow i `data pull` na klastrze (VPS robi za storage).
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
| `lichessbot transform` | CSV/parquet → `dataset.parquet` + `dataset_info.json` |
| `lichessbot train` | trening wg YAML, MLflow, rejestracja `@challenger` |
| `lichessbot arena` | mecz dwóch agentów, statystyki, PGN-y |
| `lichessbot promote` | ustawienie pierwszego `@champion` lub promocja wskazanej wersji na podstawie runu areny |
| `lichessbot export` | `@champion` → `deploy/model.pt` + `config.json` |
| `lichessbot fetch` | pobranie modelu z rejestru (opcjonalnie) |

---

## 10. Testy i CI

- `pytest` z pokryciem `--cov src` (próg 99% z szablonu),
- testy parametryzowane po `MODELS`: kształt wyjścia, brak NaN,
- test zgodności `planes_v1` z obecnym `board_to_planes` na 100 FEN-ach,
- test parsera ocen (cp, mate, jednostki, perspektywa, odrzucenia),
- test semantyki `depth=1` vs `depth>=2` dla obu stron na prostych pozycjach,
- smoke treningu na ~100 syntetycznych pozycjach (marker `slow`),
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
| 2 | `models/` + rejestr + transformer + testy kształtów | testy po `MODELS` zielone |
| 3 | `data.py`: transform + dataset + parser ocen | `dataset.parquet` + sensowny `dataset_info.json` |
| 4 | `train.py`: pętla + MLflow + checkpoint/resume | lokalny run, model jako `@challenger` |
| 5 | `search.py` + `arena.py` + promocja | inicjalizacja championa, mecz z zapisanymi wersjami i PGN-ami, promocja na podstawie runu |
| 6 | `export.py` + `engine.py` + Docker | bot gra partię na Lichessie |
| 7 (opc.) | `--source games`, cache encodingów, SPRT | — |

**Definition of Done v2-alpha:** transform → trening CNN i transformera → arena
na 100 parach → promocja → export → bot online.

---

## 12. Ryzyka i pułapki

1. **Python obrazu bota** — base image lichess-bot może mieć Pythona < 3.13.
   Dlatego pakiet może wymagać `>=3.11`, mimo że dev/train działa na 3.13.
   Alternatywa: własny obraz z `python:3.13-slim` i pinem wersji lichess-bot.
2. **POV oceny** — zawsze cp z perspektywy białych; terminale `±1e6` dla białych.
   Testy sprawdzają wybór ruchu dla obu stron.
3. **Train/serve skew** — tylko `encoding.py`; zakaz kopiowania logiki kodowania.
4. **Format ocen źródłowych** — przed przypięciem wersji zweryfikować jednostkę
   i perspektywę. Obie są jawne w konfiguracji źródła i metadanych.
5. **Wydajność** — FEN → tensor na CPU może ograniczać GPU; `num_workers`,
   `pin_memory`; opcjonalny cache planes w fazie 7.
6. **Powtórki otwarć** — zawsze para z zamianą kolorów, inaczej wynik obciążony.
7. **Preemption** — checkpoint/resume od fazy 4.
8. **Rozmiar datasetu** — 12.9M pozycji; parquet + pyarrow, monitorowanie RAM.
9. **Kaggle na klastrze** — token w env, nie w repo; pobieranie przy każdym boxie.

---

## 13. Stan obecnego szkieletu

- Pakiet przemianowany `my_project` → `lichessbot` (źródła i testy).
- `pyproject.toml`: nazwa, opis, URL-e, `requires-python`, skrypt `lichessbot`,
  ścieżki hatch/deptry.
- `.python-version` = 3.13; CI i `ruff` target = 3.13.
- `.gitignore`: `data/`, `deploy/`, `mlruns/`, `mlflow.db`, `*.pth`.
- Utworzone placeholdery: `encoding.py`, `data.py`, `models/*`, `search.py`,
  `train.py`, `arena.py`, `export.py`, `engine.py`, `configs/*.yaml`,
  `scripts/cluster_train.sh`, puste katalogi `data/raw`, `data/processed`, `deploy/`.
- Zależności produkcyjne (torch, mlflow, chess, ...) **nie są jeszcze dodane** —
  wejdą w fazie 1–4 wraz z implementacją.
- `_run.py` i `_settings.py` pozostają z szablonu; `_run.py` zostanie zastąpiony
  dispatcherem CLI.

---

## 14. Otwarte pytania

1. Docelowy obraz bota: pozostać na base image lichess-bot (i `requires-python >=3.11`)
   czy przejść na własny `python:3.13-slim`?
2. Dokładny slug, wersja, jednostka i perspektywa ocen do uzupełnienia w
   `configs/evaluations.yaml`; ewentualnie osobny dataset dla partii (`moves_uci`).
3. Domyślne wartości `min_pairs`, `min_score` i poziomu ufności oraz wybór pierwszego championa.
4. Szczegóły tokenizacji transformera (embeddingi vs one-hot, dodatkowe tokeny).
