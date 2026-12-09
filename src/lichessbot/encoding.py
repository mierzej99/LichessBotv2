"""
Board encoders shared by training, arena and the Lichess engine.

This module is the single source of truth for turning a ``chess.Board`` into a
tensor. Every architecture declares which encoder it expects (``planes_v1``,
``tokens_v1``, ...), so training and serving can never drift apart.

Skeleton only - implementation lands in phase 1. See ``techspec.md``.
"""
