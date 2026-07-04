"""Tiny Pairformer-style representation block.

The real AlphaFold 3 Pairformer is substantially more sophisticated. This
module captures the educational shape of pair/token updates without requiring
large ML dependencies in the first scaffold.
"""

from __future__ import annotations

from dataclasses import dataclass

from alphafold3_reproduction.features.builder import FeatureBatch


@dataclass(frozen=True)
class MiniRepresentation:
    token_values: tuple[float, ...]
    pair_values: tuple[tuple[float, ...], ...]


def build_mini_representation(features: FeatureBatch) -> MiniRepresentation:
    token_values = tuple(_token_value(index, token.residue_code) for index, token in enumerate(features.tokens))
    pair_values = tuple(
        tuple(_pair_value(left, right) for right in features.tokens) for left in features.tokens
    )
    return MiniRepresentation(token_values=token_values, pair_values=pair_values)


def _token_value(index: int, residue_code: str) -> float:
    return (index + 1) * 0.01 + (ord(residue_code) % 17) * 0.001


def _pair_value(left, right) -> float:
    same_chain = 1.0 if left.chain_id == right.chain_id else 0.0
    distance_hint = 1.0 / (1.0 + abs(left.residue_index - right.residue_index))
    return same_chain * distance_hint
