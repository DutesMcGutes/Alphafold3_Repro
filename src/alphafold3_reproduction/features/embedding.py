"""Deterministic token and pair embeddings for the input embedding stage.

There are no learned weights yet. The vocabulary and positional signals below
stand in for what an embedding table and positional encoding would provide,
so the rest of the pipeline (trunk, generator) has real fixed-size vectors to
operate on instead of raw residue codes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from alphafold3_reproduction.chem.residues import STANDARD_AMINO_ACIDS
from alphafold3_reproduction.features.builder import FeatureBatch, TokenRecord

EMBED_DIM = 8

AMINO_ACID_VOCAB = tuple(sorted(STANDARD_AMINO_ACIDS))


@dataclass(frozen=True)
class EmbeddingBatch:
    token_embeddings: tuple[tuple[float, ...], ...]
    pair_embeddings: tuple[tuple[tuple[float, ...], ...], ...]


def sinusoidal_position_encoding(position: int, dim: int) -> tuple[float, ...]:
    values: list[float] = []
    for index in range(dim):
        exponent = (index - index % 2) / dim
        frequency = 1.0 / (10000.0**exponent)
        angle = position * frequency
        values.append(math.sin(angle) if index % 2 == 0 else math.cos(angle))
    return tuple(values)


def vocab_embedding(residue_code: str, dim: int) -> tuple[float, ...]:
    vocab_index = AMINO_ACID_VOCAB.index(residue_code) + 1
    return tuple(math.sin(vocab_index * (component + 1) * 0.3) for component in range(dim))


def token_embedding(token: TokenRecord, dim: int = EMBED_DIM) -> tuple[float, ...]:
    position = sinusoidal_position_encoding(token.residue_index, dim)
    vocab = vocab_embedding(token.residue_code, dim)
    return tuple(p + v for p, v in zip(position, vocab))


def pair_embedding(left: TokenRecord, right: TokenRecord, dim: int = EMBED_DIM) -> tuple[float, ...]:
    same_chain = 1.0 if left.chain_id == right.chain_id else 0.0
    offset = left.residue_index - right.residue_index
    relative_position = sinusoidal_position_encoding(offset, dim)
    distance_hint = 1.0 / (1.0 + abs(offset))
    return tuple(same_chain * distance_hint * component for component in relative_position)


def build_embeddings(features: FeatureBatch, dim: int = EMBED_DIM) -> EmbeddingBatch:
    token_embeddings = tuple(token_embedding(token, dim) for token in features.tokens)
    pair_embeddings = tuple(
        tuple(pair_embedding(left, right, dim) for right in features.tokens)
        for left in features.tokens
    )
    return EmbeddingBatch(token_embeddings=token_embeddings, pair_embeddings=pair_embeddings)
