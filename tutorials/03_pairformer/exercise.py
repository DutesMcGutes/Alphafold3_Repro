from __future__ import annotations

from typing import Tuple

Vector = Tuple[float, ...]

DIM = 4
NUM_TOKENS = 5


def seed_token_vector(index: int, dim: int = DIM) -> Vector:
    """A stand-in for a real token embedding: distinct, deterministic, tiny."""
    return tuple((index + 1) * 0.1 + component * 0.01 for component in range(dim))


def seed_pair_vector(i: int, j: int, dim: int = DIM) -> Vector:
    """A stand-in for a real pair embedding: closer tokens start more alike."""
    base = 1.0 / (1.0 + abs(i - j))
    return tuple(base + component * 0.01 for component in range(dim))


def _average(*vectors: Vector) -> Vector:
    dim = len(vectors[0])
    return tuple(sum(vector[d] for vector in vectors) / len(vectors) for d in range(dim))


def token_to_pair_update(
    tokens: tuple[Vector, ...], pairs: tuple[tuple[Vector, ...], ...]
) -> tuple[tuple[Vector, ...], ...]:
    """TODO: Mix each pair vector with the two token vectors it connects."""
    n = len(tokens)
    return tuple(tuple(_average(pairs[i][j], tokens[i], tokens[j]) for j in range(n)) for i in range(n))


def triangle_update(pairs: tuple[tuple[Vector, ...], ...]) -> tuple[tuple[Vector, ...], ...]:
    """TODO: Route pair (i, j) through every third token k, AlphaFold-triangle-style.

    Pair (i, k) and pair (k, j) are multiplied together and averaged over all
    k, then blended back into pair (i, j). This is how a single block lets
    distant tokens influence each other through shared neighbors.
    """
    n = len(pairs)
    dim = len(pairs[0][0])
    updated = [[tuple()] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            mixed = [0.0] * dim
            for k in range(n):
                left, right = pairs[i][k], pairs[k][j]
                for d in range(dim):
                    mixed[d] += left[d] * right[d]
            mixed = tuple(value / n for value in mixed)
            updated[i][j] = _average(pairs[i][j], mixed)
    return tuple(tuple(row) for row in updated)


def pair_to_token_update(
    tokens: tuple[Vector, ...], pairs: tuple[tuple[Vector, ...], ...]
) -> tuple[Vector, ...]:
    """TODO: Fold the outgoing pair row for token i back into token i."""
    return tuple(_average(tokens[i], _average(*pairs[i])) for i in range(len(tokens)))


def run_pairformer(
    tokens: tuple[Vector, ...], pairs: tuple[tuple[Vector, ...], ...], num_blocks: int = 2
) -> tuple[tuple[Vector, ...], tuple[tuple[Vector, ...], ...]]:
    """TODO: Alternate token->pair, triangle, and pair->token updates."""
    for _ in range(num_blocks):
        pairs = token_to_pair_update(tokens, pairs)
        pairs = triangle_update(pairs)
        tokens = pair_to_token_update(tokens, pairs)
    return tokens, pairs


def main() -> None:
    tokens = tuple(seed_token_vector(i) for i in range(NUM_TOKENS))
    pairs = tuple(tuple(seed_pair_vector(i, j) for j in range(NUM_TOKENS)) for i in range(NUM_TOKENS))
    final_tokens, final_pairs = run_pairformer(tokens, pairs)
    print(f"tokens={len(final_tokens)} dim={len(final_tokens[0])} pair_shape={len(final_pairs)}x{len(final_pairs[0])}")
    print(f"token[0] before={tokens[0]}")
    print(f"token[0] after ={final_tokens[0]}")


if __name__ == "__main__":
    main()
