"""
Search layer shared by the arena and the Lichess engine.

``Agent`` bundles a model reference with a search depth. ``Player`` evaluates
batches of positions and chooses moves:

* ``depth == 1`` - greedy evaluation of resulting positions (no lookahead),
* ``depth >= 2`` - alpha-beta minimax.

Skeleton only - implementation lands in phase 5. See ``techspec.md``.
"""
