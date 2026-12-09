"""
Dataset transformation and loading.

``transform`` converts raw evaluation and game dumps into a model-agnostic
``dataset.parquet`` (FEN + target + split). ``ChessDataset`` encodes positions
on the fly with the encoder required by the selected architecture.

Skeleton only - implementation lands in phase 3. See ``techspec.md``.
"""
