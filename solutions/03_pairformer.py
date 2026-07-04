from __future__ import annotations

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alphafold3_reproduction.features.builder import build_features
from alphafold3_reproduction.features.embedding import build_embeddings
from alphafold3_reproduction.io.schema import parse_fold_input
from alphafold3_reproduction.trunk.pairformer import run_pairformer


def summarize_pairformer(payload: dict, num_blocks: int = 2) -> dict:
    fold_input = parse_fold_input(payload)
    features = build_features(fold_input)
    embeddings = build_embeddings(features)
    output = run_pairformer(embeddings.token_embeddings, embeddings.pair_embeddings, num_blocks=num_blocks)

    return {
        "tokens": len(output.token_representations),
        "token_dim": len(output.token_representations[0]),
        "pair_rows": len(output.pair_representations),
        "pair_cols": len(output.pair_representations[0]),
        "num_blocks": num_blocks,
        "first_token_before_rounded": [round(v, 4) for v in embeddings.token_embeddings[0]],
        "first_token_after_rounded": [round(v, 4) for v in output.token_representations[0]],
    }


def main() -> None:
    payload = json.loads((ROOT / "examples" / "lysozyme.json").read_text(encoding="utf-8"))
    print(json.dumps(summarize_pairformer(payload), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
