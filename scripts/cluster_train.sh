#!/usr/bin/env bash
#
# Ephemeral GPU-cluster bootstrap (skeleton).
#
# Intended flow (see techspec.md, section "Klaster GPU i VPS"):
#
#   git clone "$REPO" app && cd app && git checkout "$COMMIT"
#   uv sync --frozen
#   kagglehub download "$KAGGLE_DATASET" -p data/raw
#   uv run lichessbot transform --source evaluations \
#       --input data/raw/chessData.csv --out data/processed
#   uv run lichessbot train --config "$CONFIG" ${RESUME:+--resume "$RESUME"}
#
# Required environment variables:
#   REPO, COMMIT, CONFIG, MLFLOW_TRACKING_URI, KAGGLE_USERNAME, KAGGLE_KEY
# Optional:
#   RESUME (MLflow run id), KAGGLE_DATASET
