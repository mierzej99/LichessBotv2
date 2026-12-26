"""Train the move prediction model and track it in MLflow."""

import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from functools import partial
from itertools import islice
from pathlib import Path

import chess
import mlflow
import mlflow.pytorch
import torch
import yaml
from loguru import logger
from mlflow import MlflowClient
from mlflow.models import infer_signature
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, PositiveInt
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader
from tqdm import tqdm  # type: ignore[import-untyped]

from lichessbot.encoding import ENCODING_VERSION, planes_v1
from lichessbot.games import file_sha256, GamesConfig, PolicyBatch, PolicyDataset, transform_games
from lichessbot.models import build_model, ModelConfig, saved_model_config
from lichessbot.models.cnn import CNNConfig
from lichessbot.moves import MOVE_ENCODING_VERSION


_REGISTRY = 'chess-policy'
_CHECKPOINT_TAG = 'training_checkpoint'
_VERSION_TAG = 'registered_model_version'
_VERSION_EPOCH_TAG = 'registered_model_epoch'
_RESUME_FIELDS = {'model', 'batch_size', 'lr', 'lr_gamma', 'seed', 'checkpoint_eval_batches'}


class _TrainConfig(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

    model: ModelConfig = Field(default_factory=CNNConfig)
    dataset: Path
    games: GamesConfig = Field(default_factory=GamesConfig)
    batch_size: PositiveInt = 128
    lr: PositiveFloat = 0.001
    lr_gamma: float = Field(default=1, gt=0, le=1)
    epochs: PositiveInt = 1
    seed: NonNegativeInt = 42
    device: str = 'auto'
    num_workers: NonNegativeInt = 0
    checkpoint_every: PositiveInt = 1
    checkpoint_every_batches: PositiveInt = 5_000
    checkpoint_eval_batches: PositiveInt = 16


@dataclass(frozen=True)
class _EpochProgress:
    batches: int = 0
    count: int = 0
    loss_sum: float = 0


_NO_PROGRESS = _EpochProgress()


class _Training:
    def __init__(self, config: _TrainConfig) -> None:
        self.config = config
        device = config.device
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        if self.device.type not in {'cpu', 'cuda'} or (
            self.device.type == 'cuda' and not torch.cuda.is_available()
        ):
            msg = f'Device {device} unavailable; use cpu or an available CUDA device'
            raise ValueError(msg)
        if config.dataset.is_file():
            msg = 'dataset must be a split Parquet directory; run transform to regenerate it'
            raise ValueError(msg)
        if not config.dataset.exists():
            transform_games(config.games, config.dataset)

        torch.manual_seed(config.seed)
        self.model = build_model(config.model).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=config.lr_gamma)
        self.signature: dict[str, object] = {
            **config.model_dump(mode='json', include=_RESUME_FIELDS),
            'dataset_sha256': file_sha256(config.dataset / 'dataset_info.json'),
            'encoding_version': ENCODING_VERSION,
            'move_encoding_version': MOVE_ENCODING_VERSION,
        }

    def fit(self, work: Path, epoch: int, progress: _EpochProgress) -> None:
        config = self.config
        train_data, val_data = [
            PolicyDataset(config.dataset, split, config.batch_size) for split in ('train', 'val')
        ]
        if not len(train_data) or not len(val_data):
            msg = 'Training and validation splits must both have positions; transform a larger sample'
            raise ValueError(msg)
        train_loader, val_loader = [
            DataLoader(
                dataset,
                batch_size=None,
                num_workers=config.num_workers,
                pin_memory=self.device.type == 'cuda',
                generator=torch.Generator().manual_seed(config.seed),
            )
            for dataset in (train_data, val_data)
        ]
        batches_per_epoch = len(train_data)
        samples = {
            split: PolicyDataset(config.dataset, split, config.batch_size) for split in ('train', 'val')
        }
        for sample in samples.values():
            sample.set_order(config.seed, start_batch=0)

        def save_checkpoint(
            completed_epochs: int,
            saved_progress: _EpochProgress = _NO_PROGRESS,
            *,
            skip_last: bool = False,
        ) -> None:
            if skip_last and saved_progress.batches == batches_per_epoch:
                return
            step = completed_epochs * batches_per_epoch + saved_progress.batches
            self.save(work, completed_epochs, saved_progress, step=step, losses=self._sample_losses(samples))

        for current in range(epoch + 1, config.epochs + 1):
            save_at_end = current % config.checkpoint_every == 0 or current == config.epochs
            train_data.set_order(config.seed + current, progress.batches)
            description = f'Epoch {current}/{config.epochs}'
            with tqdm(
                train_loader,
                total=batches_per_epoch,
                initial=progress.batches,
                desc=f'{description} train',
                unit='batch',
                disable=None,
                leave=False,
            ) as batches:
                metrics = self.epoch(
                    batches,
                    training=True,
                    progress=progress,
                    checkpoint=partial(save_checkpoint, current - 1, skip_last=save_at_end),
                )
            progress = _NO_PROGRESS
            with tqdm(
                val_loader,
                total=len(val_data),
                desc=f'{description} val',
                unit='batch',
                disable=None,
                leave=False,
            ) as batches:
                metrics.update(self.epoch(batches, training=False))
            self.scheduler.step()
            mlflow.log_metrics(metrics, step=current, synchronous=True)
            logger.info('Epoch {}/{}: {}', current, config.epochs, metrics)
            if save_at_end:
                save_checkpoint(current)

    def _sample_losses(self, samples: dict[str, PolicyDataset]) -> dict[str, float]:
        was_training = self.model.training
        try:
            with torch.inference_mode():
                return {
                    f'checkpoint_{split}_loss': self.epoch(
                        islice(dataset, self.config.checkpoint_eval_batches),
                        training=False,
                    )['val_loss']
                    for split, dataset in samples.items()
                }
        finally:
            self.model.train(was_training)

    def epoch(
        self,
        loader: Iterable[PolicyBatch],
        *,
        training: bool,
        progress: _EpochProgress = _NO_PROGRESS,
        checkpoint: Callable[[_EpochProgress], None] | None = None,
    ) -> dict[str, float]:
        self.model.train(training)
        totals = torch.zeros(3, dtype=torch.float64, device=self.device)
        totals[0] = progress.loss_sum
        count = progress.count
        with torch.set_grad_enabled(training):
            for step, batch in enumerate(loader, start=progress.batches + 1):
                boards, labels, legal = (tensor.to(self.device, non_blocking=True) for tensor in batch)
                logits: torch.Tensor = self.model(boards).masked_fill(~legal, -torch.inf)
                loss = cross_entropy(logits, labels)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    torch.autograd.backward(loss)
                    self.optimizer.step()
                else:
                    hits = logits.topk(5).indices.eq(labels[:, None])
                    totals[1] += hits[:, 0].sum()
                    totals[2] += hits.any(dim=1).sum()
                count += len(labels)
                totals[0] += loss.detach() * len(labels)
                if checkpoint is not None and step % self.config.checkpoint_every_batches == 0:
                    checkpoint(_EpochProgress(step, count, totals[0].item()))
        loss_value, top1, top5 = (totals / count).tolist()
        if not math.isfinite(loss_value):
            msg = 'Encountered non-finite training loss'
            raise ValueError(msg)
        if training:
            return {'train_loss': loss_value}
        return {'val_loss': loss_value, 'top1_accuracy': top1, 'top5_accuracy': top5}

    def save(
        self,
        work: Path,
        epoch: int,
        progress: _EpochProgress,
        *,
        step: int,
        losses: dict[str, float],
    ) -> None:
        directory = f'checkpoints/epoch-{epoch:06d}'
        if progress.batches:
            directory = f'checkpoints/epoch-{epoch + 1:06d}/batch-{progress.batches:09d}'
        path = work / 'last.pt'
        torch.save(
            {
                'model': self.model.state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict(),
                'epoch': epoch,
                'signature': self.signature,
                'progress': asdict(progress),
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None,
            },
            path,
        )
        mlflow.log_artifact(str(path), artifact_path=directory)
        mlflow.log_metrics(losses, step=step, synchronous=True)
        mlflow.set_tag(_CHECKPOINT_TAG, f'{directory}/last.pt', synchronous=True)
        if progress.batches:
            logger.info('Checkpoint: epoch {}, batch {}', epoch + 1, progress.batches)

    def restore(self, path: Path) -> tuple[int, _EpochProgress]:
        state = torch.load(path, map_location='cpu', weights_only=True)
        # Older policy checkpoints included value-only settings in their signatures.
        original_signature = state['signature']
        signature = {
            key: value for key, value in original_signature.items() if key not in {'target', 'model_kwargs'}
        }
        signature.setdefault('checkpoint_eval_batches', self.config.checkpoint_eval_batches)
        signature['model'] = saved_model_config(signature['model'], state['model']).model_dump()
        if signature != self.signature:
            msg = 'Resume requires the same dataset contents, encoding and training parameters'
            raise ValueError(msg)
        epoch: int = state['epoch']
        progress = _EpochProgress(**state.get('progress', {}))
        checkpoint_epoch = epoch + bool(progress.batches)
        if checkpoint_epoch > self.config.epochs:
            msg = f'Checkpoint already reached {checkpoint_epoch}; configured epochs: {self.config.epochs}'
            raise ValueError(msg)
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['torch_rng'])
        if self.device.type == 'cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state(state['cuda_rng'], self.device)
        return epoch, progress


def _git_commit() -> str:
    git = shutil.which('git')
    if git is None:
        return 'unavailable'
    result = subprocess.run([git, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False)  # noqa: S603
    return result.stdout.strip() if result.returncode == 0 else 'unavailable'


def _register(client: MlflowClient, training: _Training, run_id: str) -> str:
    epoch = str(training.config.epochs)
    tags = client.get_run(run_id).data.tags
    if tags.get(_VERSION_EPOCH_TAG) == epoch and (version := tags.get(_VERSION_TAG)):
        return version
    model = training.model.cpu().eval()
    position = planes_v1(chess.Board())
    # Exporting with two positions keeps the batch dimension dynamic.
    example = torch.stack([position, position])
    with torch.inference_mode():
        logits = model(example).numpy()
    info = mlflow.pytorch.log_model(
        model,
        name='policy_model',
        registered_model_name=_REGISTRY,
        serialization_format='pt2',
        input_example=example,
        signature=infer_signature(example.numpy(), logits),
        metadata={
            'model': training.config.model.model_dump(),
            'encoding': 'planes_v1',
            'encoding_version': ENCODING_VERSION,
            'move_encoding_version': MOVE_ENCODING_VERSION,
        },
        pip_requirements=mlflow.pytorch.get_default_pip_requirements(),
    )
    version = str(info.registered_model_version)
    client.set_registered_model_alias(_REGISTRY, 'challenger', version)
    mlflow.set_tags({_VERSION_TAG: version, _VERSION_EPOCH_TAG: epoch}, synchronous=True)
    return version


def train(config_path: Path, resume: str | None = None) -> str:
    """
    Train and register a policy model, optionally resuming an MLflow run.

    :param config_path: YAML with dataset and training parameters
    :param resume: existing MLflow run ID with an uploaded checkpoint
    :return: MLflow run ID
    """
    config_text = config_path.read_text(encoding='utf-8')
    config = _TrainConfig.model_validate(yaml.safe_load(config_text))
    training = _Training(config)

    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI') or 'sqlite:///mlflow.db')
    client = MlflowClient()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        epoch, progress = 0, _NO_PROGRESS
        if resume is not None:
            artifact = client.get_run(resume).data.tags.get(_CHECKPOINT_TAG)
            if artifact is None:
                msg = f'MLflow run {resume} has no completed checkpoint'
                raise ValueError(msg)
            checkpoint = client.download_artifacts(resume, artifact, str(work))
            epoch, progress = training.restore(Path(checkpoint))
        else:
            mlflow.set_experiment(_REGISTRY)
        with mlflow.start_run(run_id=resume) as run:
            run_id: str = run.info.run_id
            logger.info(
                'MLflow run {} on {} (completed epochs: {}, batches: {})',
                run_id,
                training.device,
                epoch,
                progress.batches,
            )
            if resume is None:
                lock = Path('uv.lock')
                mlflow.log_params({
                    **config.model_dump(mode='json'),
                    **training.signature,
                    'model': config.model.name,
                    **{f'model.{key}': value for key, value in config.model.model_dump().items()},
                    'git_commit': _git_commit(),
                    'uv_lock_sha256': file_sha256(lock) if lock.is_file() else 'unavailable',
                })
            (work / 'config.yaml').write_text(config_text, encoding='utf-8')
            mlflow.log_artifact(str(work / 'config.yaml'))
            training.fit(work, epoch, progress)
            version = _register(client, training, run_id)
            logger.info('Run {}: models:/{}/{} registered', run_id, _REGISTRY, version)
    return run_id
