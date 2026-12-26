# LichessBot v2

Chess move prediction with PyTorch and MLflow.

The full implementation plan lives in [techspec.md](techspec.md).

## First training run

From the repository root, use Python 3.13:

```bash
uv sync --locked --python 3.13
uv run lichessbot train
```

This trains a shallow CNN to predict the next played move using
[`angeluriot/chess_games`](https://huggingface.co/datasets/angeluriot/chess_games).
Training reuses `data/processed/games/` if present. Otherwise it prepares
the data from `data/raw/chess_games.parquet`; if that file is also absent,
the first run downloads the pinned 7.31 GB Parquet file automatically.
By default every played move in every valid game contributes an example. The
transform writes `train.parquet`, `val.parquet`, and `test.parquet` inside the
dataset directory, plus checksums and row counts in `dataset_info.json`. The
split is 98/1/1 by game hash. Identical positions from different games can
appear in different splits.

The full transform can take substantial time and disk space. For a smaller run,
set `games.max_games: 5000` and choose a separate `dataset` path in
`configs/cnn_shallow.yaml`. The `--max-games` option does the same for a manual
transform:

```bash
uv run lichessbot transform --source games --max-games 5000 --out data/processed/smoke
```

This writes `data/processed/smoke/games/`. Set `dataset` to that directory
to train on it. The former sampled `games.parquet` file is a separate dataset
and will not be used by the new default configuration.

The model emits 4,272 logits per position. Training masks illegal moves before
cross-entropy and reports top-1 and top-5 accuracy. The resulting model is
registered as `chess-policy@challenger` in local MLflow (`mlflow.db`, artifacts in
`mlruns/`). `device: auto` selects CUDA when available and CPU otherwise.
Set `MLFLOW_TRACKING_URI` to use a remote server; reuse that URI and run ID to resume:

```bash
uv run lichessbot train --resume RUN_ID
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Training streams one Parquet row group per worker at a time and shuffles both
the groups and the examples within each group. Checkpoints are uploaded every
`checkpoint_every_batches` training batches (5,000 by default) for the new
dataset format. Each checkpoint logs `checkpoint_train_loss` and
`checkpoint_val_loss` at the same global batch step using fixed samples
(`checkpoint_eval_batches` batches per split). Resuming continues at the next batch; interrupted validation
restarts from the beginning of that validation split. To extend a completed
run, increase `epochs` in the YAML before resuming.
To test the pipeline without the download, run
`uv run pytest --no-cov tests/lichessbot/test_games.py`.

To start a new run with the small ResNet or a transformer on the same prepared dataset:

```bash
uv run lichessbot train --config configs/resnet_small.yaml
uv run lichessbot train --config configs/transformer.yaml
uv run lichessbot train --config configs/transformer_deep.yaml
```

The transformer presets use three and six encoder blocks, respectively. Copy
a preset and edit `model` to try different dimensions on the same dataset:

```yaml
model:
  name: transformer
  layers: 6
  embedding_dim: 128
  heads: 8
  feedforward_dim: 256
  dropout: 0.1
  hidden_dim: 128
```

`embedding_dim` must be divisible by `heads`. For `cnn` set `channels` and
`hidden_dim`; `resnet` also takes `blocks`. Start a new run when changing these
parameters. MLflow records them as `model.*`, and checkpoints and exports include
the full architecture. Legacy preset names and deployments are still supported.
For early ResNet checkpoints with a 64-wide head, set `hidden_dim: 64` to resume.

## Play on Lichess in Docker

Export the latest saved checkpoint of a run (including unfinished runs), then
mount the export into the container. Use an existing Lichess BOT account and
provide its `bot:play` token in the `LICHESS_BOT_TOKEN` environment variable.
Rebuild the bot image once for the parameterized model format. After that,
restart the container to load new weights and dimensions from `deploy/`.
The bot accepts casual standard chess challenges.

```bash
uv run lichessbot export --run RUN_ID
docker build -t lichessbot-v2 .
docker run --rm -e LICHESS_BOT_TOKEN -v "$PWD/deploy:/lichess-bot/deploy:ro" lichessbot-v2
```

## Development

Install dependencies with `uv sync --locked --python 3.13`. Run the same checks as CI:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

[Changelog](CHANGELOG.md)
