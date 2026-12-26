"""Export an MLflow training checkpoint as CPU inference weights."""

import json
import os
import tempfile
from pathlib import Path

import torch
from mlflow import MlflowClient

from lichessbot.engine import ENCODING_CONFIG
from lichessbot.models import build_model, saved_model_config


def export_checkpoint(run_id: str, out: Path) -> Path:
    """
    Export the latest completed checkpoint of the specified MLflow run.

    :param run_id: MLflow run ID
    :param out: deployment directory
    :return: path to the exported weights
    """
    client = MlflowClient(tracking_uri=os.getenv('MLFLOW_TRACKING_URI') or 'sqlite:///mlflow.db')
    artifact = client.get_run(run_id).data.tags.get('training_checkpoint')
    if artifact is None:
        msg = f'MLflow run {run_id} has no completed checkpoint'
        raise ValueError(msg)

    with tempfile.TemporaryDirectory() as download:
        path = client.download_artifacts(run_id, artifact, download)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    signature = checkpoint['signature']
    encodings_match = all(signature.get(key) == value for key, value in ENCODING_CONFIG.items())
    if 'model' not in signature or not encodings_match:
        msg = f'Unsupported model or encoding in checkpoint {artifact}'
        raise ValueError(msg)

    architecture = saved_model_config(signature['model'], checkpoint['model'])
    model = build_model(architecture)
    model.load_state_dict(checkpoint['model'])
    config = {'model': architecture.model_dump(), **ENCODING_CONFIG}
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as staging:
        directory = Path(staging)
        torch.save(model.state_dict(), directory / 'model.pt')
        (directory / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
        (directory / 'config.json').replace(out / 'config.json')
        (directory / 'model.pt').replace(out / 'model.pt')
    return out / 'model.pt'
