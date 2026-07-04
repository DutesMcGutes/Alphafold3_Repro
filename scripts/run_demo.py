from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alphafold3_reproduction.export.mmcif import to_mmcif
from alphafold3_reproduction.features.builder import build_features
from alphafold3_reproduction.generator.diffusion_stub import sample_coordinates
from alphafold3_reproduction.io.schema import load_fold_input
from alphafold3_reproduction.trunk.mini_pairformer import build_mini_representation


def main() -> None:
    input_path = ROOT / "examples" / "lysozyme.json"
    output_dir = ROOT / "examples" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "lysozyme_demo.cif"

    fold_input = load_fold_input(input_path)
    features = build_features(fold_input)
    representation = build_mini_representation(features)
    coordinates = sample_coordinates(features, representation, seed=fold_input.model_seeds[0])
    output_path.write_text(to_mmcif(features, coordinates), encoding="utf-8")

    print(f"Wrote {output_path}")
    print(f"Chains: {len(fold_input.proteins)}")
    print(f"Tokens: {len(features.tokens)}")
    print(f"Atoms: {len(features.atoms)}")


if __name__ == "__main__":
    main()
