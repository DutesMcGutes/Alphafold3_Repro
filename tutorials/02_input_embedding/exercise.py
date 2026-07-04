from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

EMBED_DIM = 8
AMINO_ACIDS = tuple(sorted("ACDEFGHIKLMNPQRSTVWY"))


@dataclass(frozen=True)
class TutorialToken:
    index: int
    chain_id: str
    residue_index: int
    residue_code: str


def build_tokens(payload: dict) -> list[TutorialToken]:
    tokens: list[TutorialToken] = []
    for entry in payload["sequences"]:
        protein = entry["protein"]
        chain_ids = protein["id"]
        if isinstance(chain_ids, str):
            chain_ids = [chain_ids]
        for chain_id in chain_ids:
            for residue_index, residue_code in enumerate(protein["sequence"], start=1):
                tokens.append(
                    TutorialToken(
                        index=len(tokens),
                        chain_id=chain_id,
                        residue_index=residue_index,
                        residue_code=residue_code,
                    )
                )
    return tokens


def sinusoidal_position_encoding(position: int, dim: int) -> tuple[float, ...]:
    """TODO: Alternate sin/cos bands at geometrically spaced frequencies.

    This is the same construction used in the original Transformer paper: it
    gives every position a unique, smoothly varying fingerprint instead of a
    raw integer index.
    """
    values: list[float] = []
    for index in range(dim):
        exponent = (index - index % 2) / dim
        frequency = 1.0 / (10000.0**exponent)
        angle = position * frequency
        values.append(math.sin(angle) if index % 2 == 0 else math.cos(angle))
    return tuple(values)


def vocab_embedding(residue_code: str, dim: int) -> tuple[float, ...]:
    """TODO: Give every amino acid its own deterministic fixed vector.

    A real model would learn this table. Here we derive it from the
    vocabulary index with a fixed formula, so it is reproducible without any
    training step.
    """
    vocab_index = AMINO_ACIDS.index(residue_code) + 1
    return tuple(math.sin(vocab_index * (component + 1) * 0.3) for component in range(dim))


def token_embedding(token: TutorialToken, dim: int = EMBED_DIM) -> tuple[float, ...]:
    """TODO: Combine positional and vocabulary signals into one token vector."""
    position = sinusoidal_position_encoding(token.residue_index, dim)
    vocab = vocab_embedding(token.residue_code, dim)
    return tuple(p + v for p, v in zip(position, vocab))


def pair_embedding(left: TutorialToken, right: TutorialToken, dim: int = EMBED_DIM) -> tuple[float, ...]:
    """TODO: Encode same-chain relative position as a pair vector.

    Pair features let the trunk reason about token-to-token relationships
    directly, instead of only per-token features.
    """
    same_chain = 1.0 if left.chain_id == right.chain_id else 0.0
    offset = left.residue_index - right.residue_index
    relative_position = sinusoidal_position_encoding(offset, dim)
    distance_hint = 1.0 / (1.0 + abs(offset))
    return tuple(same_chain * distance_hint * component for component in relative_position)


def main() -> None:
    payload = json.loads((ROOT / "examples" / "lysozyme.json").read_text(encoding="utf-8"))
    tokens = build_tokens(payload)
    token_embeddings = [token_embedding(token) for token in tokens]
    pair_row = [pair_embedding(tokens[0], other) for other in tokens]
    print(f"tokens={len(tokens)} embed_dim={len(token_embeddings[0])} pair_row_len={len(pair_row)}")


if __name__ == "__main__":
    main()
