from __future__ import annotations

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alphafold3_reproduction.features.builder import build_features
from alphafold3_reproduction.io.schema import parse_fold_input
from alphafold3_reproduction.trunk.mini_pairformer import build_mini_representation


def summarize_feature_extraction(payload: dict) -> dict:
    fold_input = parse_fold_input(payload)
    features = build_features(fold_input)
    representation = build_mini_representation(features)
    return {
        "name": fold_input.name,
        "chains": len(fold_input.proteins),
        "tokens": len(features.tokens),
        "atoms": len(features.atoms),
        "pair_rows": len(representation.pair_values),
        "pair_cols": len(representation.pair_values[0]) if representation.pair_values else 0,
        "first_token": features.tokens[0].residue_code if features.tokens else None,
        "first_atom": features.atoms[0].atom_name if features.atoms else None,
    }


def main() -> None:
    payload = json.loads((ROOT / "examples" / "lysozyme.json").read_text(encoding="utf-8"))
    print(json.dumps(summarize_feature_extraction(payload), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

