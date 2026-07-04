from __future__ import annotations

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alphafold3_reproduction.export.mmcif import to_mmcif
from alphafold3_reproduction.features.builder import build_features
from alphafold3_reproduction.features.embedding import build_embeddings
from alphafold3_reproduction.generator.diffusion import run_diffusion
from alphafold3_reproduction.io.schema import parse_fold_input
from alphafold3_reproduction.trunk.pairformer import run_pairformer


def run_inference(payload: dict, seed: int = 1) -> str:
    """TODO: Chain every chapter's stage into one end-to-end prediction.

    Stage 1 (chapter 01): JSON -> tokens, atoms, masks.
    Stage 2 (chapter 02): tokens -> token and pair embeddings.
    Stage 3 (chapter 03): embeddings -> refined trunk representation.
    Stage 4 (chapter 04): representation -> atom coordinates via diffusion.
    Stage 5 (this chapter): coordinates -> mmCIF text.

    The trunk representation is not yet consumed by the diffusion sampler --
    that hand-off is the natural next step once a trained model exists.
    """
    fold_input = parse_fold_input(payload)
    features = build_features(fold_input)
    embeddings = build_embeddings(features)
    run_pairformer(embeddings.token_embeddings, embeddings.pair_embeddings)
    coordinates = run_diffusion(features, seed=seed)
    return to_mmcif(features, coordinates)


def main() -> None:
    payload = json.loads((ROOT / "examples" / "lysozyme.json").read_text(encoding="utf-8"))
    mmcif_text = run_inference(payload)

    output_path = ROOT / "examples" / "outputs" / "lysozyme_full_pipeline.cif"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(mmcif_text, encoding="utf-8")

    atom_lines = [line for line in mmcif_text.splitlines() if line.startswith("ATOM ")]
    print(f"Wrote {output_path}")
    print(f"atom_lines={len(atom_lines)}")


if __name__ == "__main__":
    main()
