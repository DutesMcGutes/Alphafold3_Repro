"""A tiny, dependency-free Pairformer-style trunk.

The real AlphaFold 3 Pairformer alternates triangular pair updates with
token-pair communication across many learned attention layers. This module
keeps the same alternating structure: token-to-pair, pair-to-pair (triangle),
then pair-to-token. It just replaces every learned projection with plain
elementwise averaging so it runs with nothing but the standard library.

Vectors are plain tuples of floats; a "batch" is nested tuples of them. This
keeps the block readable at the cost of the speed a tensor library would give.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

Vector = Tuple[float, ...]


@dataclass(frozen=True)
class PairformerOutput:
    token_representations: tuple[Vector, ...]
    pair_representations: tuple[tuple[Vector, ...], ...]


def _average(*vectors: Vector) -> Vector:
    dim = len(vectors[0])
    return tuple(sum(vector[d] for vector in vectors) / len(vectors) for d in range(dim))


def token_to_pair_update(
    token_representations: tuple[Vector, ...],
    pair_representations: tuple[tuple[Vector, ...], ...],
) -> tuple[tuple[Vector, ...], ...]:
    """Blend each pair vector with its two owning token vectors."""
    return tuple(
        tuple(
            _average(pair_representations[i][j], token_representations[i], token_representations[j])
            for j in range(len(token_representations))
        )
        for i in range(len(token_representations))
    )


def triangle_update(pair_representations: tuple[tuple[Vector, ...], ...]) -> tuple[tuple[Vector, ...], ...]:
    """Let every pair (i, j) see evidence routed through a third token k.

    This mirrors the role of AlphaFold's triangular multiplicative update:
    pair (i, j) is refined using pairs (i, k) and (k, j) for every k, so
    information can propagate across the whole token graph in one block.
    """
    n = len(pair_representations)
    dim = len(pair_representations[0][0])
    updated: list[list[Vector]] = [[tuple()] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            mixed = [0.0] * dim
            for k in range(n):
                left = pair_representations[i][k]
                right = pair_representations[k][j]
                for d in range(dim):
                    mixed[d] += left[d] * right[d]
            mixed = tuple(value / n for value in mixed)
            updated[i][j] = _average(pair_representations[i][j], mixed)

    return tuple(tuple(row) for row in updated)


def pair_to_token_update(
    token_representations: tuple[Vector, ...],
    pair_representations: tuple[tuple[Vector, ...], ...],
) -> tuple[Vector, ...]:
    """Fold the outgoing pair row for token i back into its token vector."""
    updated = []
    for i, token_vector in enumerate(token_representations):
        row = pair_representations[i]
        row_mean = _average(*row)
        updated.append(_average(token_vector, row_mean))
    return tuple(updated)


def run_pairformer(
    token_representations: tuple[Vector, ...],
    pair_representations: tuple[tuple[Vector, ...], ...],
    num_blocks: int = 2,
) -> PairformerOutput:
    tokens = token_representations
    pairs = pair_representations
    for _ in range(num_blocks):
        pairs = token_to_pair_update(tokens, pairs)
        pairs = triangle_update(pairs)
        tokens = pair_to_token_update(tokens, pairs)
    return PairformerOutput(token_representations=tokens, pair_representations=pairs)
