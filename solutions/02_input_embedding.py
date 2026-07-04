from __future__ import annotations

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alphafold3_reproduction.features.builder import build_features
from alphafold3_reproduction.features.embedding import EMBED_DIM, build_embeddings
from alphafold3_reproduction.io.schema import parse_fold_input


def summarize_input_embedding(payload: dict) -> dict:
    fold_input = parse_fold_input(payload)
    features = build_features(fold_input)
    embeddings = build_embeddings(features)
    first_token_embedding = embeddings.token_embeddings[0]
    return {
        "tokens": len(features.tokens),
        "embed_dim": EMBED_DIM,
        "token_embedding_len": len(first_token_embedding),
        "pair_rows": len(embeddings.pair_embeddings),
        "pair_cols": len(embeddings.pair_embeddings[0]),
        "first_token_embedding_rounded": [round(value, 4) for value in first_token_embedding],
        "self_pair_embedding_rounded": [
            round(value, 4) for value in embeddings.pair_embeddings[0][0]
        ],
    }


def main() -> None:
    payload = json.loads((ROOT / "examples" / "lysozyme.json").read_text(encoding="utf-8"))
    print(json.dumps(summarize_input_embedding(payload), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
