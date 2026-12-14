#!/usr/bin/env bash
#
# Ephemeral GPU-cluster bootstrap (skeleton).
#
# Intended flow (see techspec.md, section "Klaster GPU i VPS"):
#
#   git clone "$REPO" app && cd app && git checkout "$COMMIT"
#   uv sync --frozen
#   Policy training downloads the pinned games dataset only if both local copies are missing.
#   uv run lichessbot train --config "$CONFIG" ${RESUME:+--resume "$RESUME"}
#
# Required environment variables:
#   REPO, COMMIT, CONFIG, MLFLOW_TRACKING_URI
# Optional:
#   RESUME (MLflow run id)
