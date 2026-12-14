"""Prepare next-move examples from the pinned Hugging Face games dataset."""

import hashlib
import json
import random
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from urllib.request import urlopen

import chess
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import torch
from loguru import logger
from pydantic import BaseModel, ConfigDict, PositiveInt
from torch.utils.data import get_worker_info, IterableDataset

from lichessbot.encoding import planes_v1
from lichessbot.moves import legal_move_mask, MOVE_ENCODING_VERSION, move_index


GAMES_REPO = 'angeluriot/chess_games'
GAMES_REVISION = '54481020793f8b19c70c445f2b12ea8f39d941de'
_GAMES_URL = f'https://huggingface.co/datasets/{GAMES_REPO}/resolve/{GAMES_REVISION}/dataset.parquet'
_GAMES_SHA256 = 'b041545683043ff7ce8717b8385a4257e8236f6240616aaa082aed5fdae2277e'
SPLITS = ('train', 'val', 'test')
_SCHEMA = pa.schema([('fen', pa.string()), ('move', pa.int16())])
_SCHEMA = _SCHEMA.with_metadata({'move_encoding_version': MOVE_ENCODING_VERSION})
_TRAIN_PERCENT = 98
_BATCH_SIZE = 512
_ROW_GROUP_SIZE = 16_384


class GamesConfig(BaseModel):
    """Local download cache and limits for preparing games."""

    model_config = ConfigDict(extra='forbid')

    raw: Path = Path('data/raw/chess_games.parquet')
    max_games: PositiveInt | None = None


def file_sha256(path: Path) -> str:
    """
    Hash a file without loading it into memory.

    :param path: file to hash
    :return: hex-encoded SHA-256 digest
    """
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _raw_file(path: Path) -> Path:
    if path.is_file():
        return path
    logger.info('Downloading {} at {} to {} (7.31 GB)', GAMES_REPO, GAMES_REVISION, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        download = Path(directory) / path.name
        # The URL is the fixed HTTPS repository revision above.
        with urlopen(_GAMES_URL, timeout=60) as response, download.open('wb') as stream:
            shutil.copyfileobj(response, stream)
        if file_sha256(download) != _GAMES_SHA256:
            msg = 'Downloaded games file does not match the pinned Hugging Face revision'
            raise ValueError(msg)
        download.replace(path)
    return path


def _games(path: Path) -> Iterator[list[str]]:
    with pq.ParquetFile(path) as source:
        if 'moves_uci' not in source.schema_arrow.names:
            msg = 'Game data must have a moves_uci column'
            raise ValueError(msg)
        for batch in source.iter_batches(batch_size=_BATCH_SIZE, columns=['moves_uci']):
            yield from batch[0].to_pylist()


def _examples(moves: list[str]) -> list[tuple[str, int, int]]:
    if not moves:
        return []
    bucket = int.from_bytes(hashlib.sha256(' '.join(moves).encode()).digest()[:8]) % 100
    split = 0 if bucket < _TRAIN_PERCENT else bucket - _TRAIN_PERCENT + 1
    board = chess.Board()
    examples = []
    for uci in moves:
        fen = board.fen(en_passant='fen')
        move = board.push_uci(uci)
        if not move:
            msg = 'Null moves are not supported in standard games'
            raise ValueError(msg)
        examples.append((fen, move_index(move), split))
    return examples


def _positions(config: GamesConfig, raw: Path) -> Iterator[tuple[str, int, int]]:
    rejected = 0
    for number, moves in enumerate(islice(_games(raw), config.max_games), start=1):
        try:
            yield from _examples(moves)
        except (TypeError, ValueError):
            rejected += 1
        if number % 100_000 == 0:
            logger.info('Processed {} games ({} rejected)', number, rejected)
    logger.info('Skipped {} games with invalid moves', rejected)


def _write_rows(writer: pq.ParquetWriter, rows: Sequence[tuple[str, int]]) -> None:
    if rows:
        fens, moves = zip(*rows, strict=True)
        writer.write_table(pa.Table.from_arrays([fens, moves], schema=_SCHEMA))


def _write_splits(staging: Path, config: GamesConfig, raw: Path) -> list[int]:
    counts = [0, 0, 0]
    buffers: list[list[tuple[str, int]]] = [[], [], []]
    with ExitStack() as stack:
        writers = [
            stack.enter_context(pq.ParquetWriter(staging / f'{split}.parquet', _SCHEMA)) for split in SPLITS
        ]
        for fen, move, split_index in _positions(config, raw):
            buffer = buffers[split_index]
            buffer.append((fen, move))
            counts[split_index] += 1
            if len(buffer) == _ROW_GROUP_SIZE:
                _write_rows(writers[split_index], buffer)
                buffer.clear()
        for writer, buffer in zip(writers, buffers, strict=True):
            _write_rows(writer, buffer)
    return counts


def transform_games(config: GamesConfig, dataset: Path) -> Path:
    """
    Download games if necessary and write all positions to split Parquet files.

    :param config: raw cache path and optional game limit
    :param dataset: destination dataset directory
    :return: path to the generated dataset directory
    """
    if dataset.exists():
        msg = f'Dataset {dataset} already exists; choose a different output directory'
        raise FileExistsError(msg)
    raw = _raw_file(config.raw)
    dataset.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dataset.parent) as directory:
        staging = Path(directory) / dataset.name
        staging.mkdir()
        counts = _write_splits(staging, config, raw)
        if not counts[0] or not counts[1]:
            msg = f'Policy data needs train and validation positions (train/val/test: {counts})'
            raise ValueError(msg)
        metadata = {
            'format_version': 2,
            'move_encoding_version': MOVE_ENCODING_VERSION,
            'default_source': f'{GAMES_REPO}@{GAMES_REVISION}',
            'max_games': config.max_games,
            'splits': {
                split: {'rows': count, 'sha256': file_sha256(staging / f'{split}.parquet')}
                for split, count in zip(SPLITS, counts, strict=True)
            },
        }
        (staging / 'dataset_info.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        staging.rename(dataset)
    logger.info('Prepared {} policy positions (train/val/test: {})', sum(counts), counts)
    return dataset


type PolicyBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class PolicyDataset(IterableDataset[PolicyBatch]):
    """
    Stream prebatched policy examples from bounded Parquet row groups.

    :param path: directory with one Parquet file per split
    :param split: split name (train, val or test)
    :param batch_size: maximum number of examples in a batch
    """

    def __init__(self, path: Path, split: str, batch_size: int) -> None:
        self._path = path / f'{split}.parquet'
        self._batch_size = batch_size
        self._seed: int | None = None
        self._start = 0
        with pq.ParquetFile(self._path) as source:
            metadata = source.schema_arrow.metadata or {}
            if metadata.get(b'move_encoding_version') != MOVE_ENCODING_VERSION.encode():
                msg = 'Incompatible move encoding; regenerate the dataset with transform --source games'
                raise ValueError(msg)
            self._sizes: list[int] = [
                (source.metadata.row_group(group).num_rows + batch_size - 1) // batch_size
                for group in range(source.num_row_groups)
            ]

    def set_order(self, seed: int, start_batch: int) -> None:
        """
        Set the deterministic order and starting offset for the next iterator.

        :param seed: unique shuffling seed for the epoch
        :param start_batch: number of batches already consumed in that order
        """
        self._seed = seed
        self._start = start_batch

    def __len__(self) -> int:
        return sum(self._sizes) - self._start

    def _row_batches(self, table: pa.Table, seed: int | None, batches: range) -> Iterator[PolicyBatch]:
        fens = table['fen'].to_pylist()
        moves = table['move'].to_pylist()
        order = list(range(len(fens)))
        if seed is not None:
            random.Random(seed).shuffle(order)  # noqa: S311 - reproducible shuffling
        for batch in batches:
            start = batch * self._batch_size
            indices = order[start : start + self._batch_size]
            boards = [chess.Board(fens[index]) for index in indices]
            yield (
                torch.stack([planes_v1(board) for board in boards]),
                torch.tensor([moves[index] for index in indices], dtype=torch.long),
                torch.stack([legal_move_mask(board) for board in boards]),
            )

    def __iter__(self) -> Iterator[PolicyBatch]:
        worker = get_worker_info()
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        groups = list(range(len(self._sizes)))
        if self._seed is not None:
            random.Random(self._seed).shuffle(groups)  # noqa: S311 - reproducible shuffling
        offset = 0
        with pq.ParquetFile(self._path) as source:
            for group in groups:
                # Workers emit every nth batch in the global order. DataLoader merges that order.
                first = max(offset, self._start)
                first += (worker_id - (first - self._start)) % workers
                end = offset + self._sizes[group]
                if first < end:
                    table = source.read_row_group(group, columns=['fen', 'move'], use_threads=False)
                    seed = None if self._seed is None else self._seed + group
                    yield from self._row_batches(table, seed, range(first - offset, end - offset, workers))
                offset = end
