from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alphafold3_reproduction.export.mmcif import to_mmcif
from alphafold3_reproduction.features.builder import build_features
from alphafold3_reproduction.features.embedding import EMBED_DIM, build_embeddings
from alphafold3_reproduction.generator.diffusion import run_diffusion
from alphafold3_reproduction.generator.diffusion_stub import sample_coordinates
from alphafold3_reproduction.generator.tiny import generate_demo_coordinates
from alphafold3_reproduction.io.schema import parse_fold_input
from alphafold3_reproduction.trunk.mini_pairformer import build_mini_representation
from alphafold3_reproduction.trunk.pairformer import run_pairformer


class PipelineTests(unittest.TestCase):
    def test_parse_protein_input(self) -> None:
        fold_input = parse_fold_input(
            {
                "name": "small",
                "sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}],
                "modelSeeds": [7],
                "dialect": "alphafold3",
                "version": 1,
            }
        )

        self.assertEqual(fold_input.name, "small")
        self.assertEqual(fold_input.residue_count, 4)
        self.assertEqual(fold_input.model_seeds, (7,))

    def test_feature_shapes(self) -> None:
        fold_input = parse_fold_input(
            {"sequences": [{"protein": {"id": ["A", "B"], "sequence": "AC"}}]}
        )
        features = build_features(fold_input)

        self.assertEqual(len(features.tokens), 4)
        self.assertEqual(len(features.atoms), 16)
        self.assertEqual(len(features.token_mask), 4)
        self.assertEqual(len(features.atom_mask), 16)

    def test_demo_export_contains_atoms(self) -> None:
        fold_input = parse_fold_input({"sequences": [{"protein": {"id": "A", "sequence": "AC"}}]})
        features = build_features(fold_input)
        representation = build_mini_representation(features)
        coordinates = sample_coordinates(features, representation)
        mmcif = to_mmcif(features, coordinates)

        self.assertIn("data_alphafold3_reproduction_prediction", mmcif)
        self.assertIn("_atom_site.Cartn_x", mmcif)
        atom_lines = [line for line in mmcif.splitlines() if line.startswith("ATOM ")]
        self.assertEqual(len(atom_lines), len(features.atoms))
        self.assertTrue(atom_lines[0].startswith("ATOM"))

    def test_invalid_sequence_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_fold_input({"sequences": [{"protein": {"id": "A", "sequence": "ABZ"}}]})

    def test_mini_representation_shapes(self) -> None:
        fold_input = parse_fold_input({"sequences": [{"protein": {"id": "A", "sequence": "ACD"}}]})
        features = build_features(fold_input)
        representation = build_mini_representation(features)

        self.assertEqual(len(representation.token_values), 3)
        self.assertEqual(len(representation.pair_values), 3)
        self.assertEqual(len(representation.pair_values[0]), 3)

    def test_embedding_shapes(self) -> None:
        fold_input = parse_fold_input({"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]})
        features = build_features(fold_input)
        embeddings = build_embeddings(features)

        self.assertEqual(len(embeddings.token_embeddings), 4)
        self.assertEqual(len(embeddings.token_embeddings[0]), EMBED_DIM)
        self.assertEqual(len(embeddings.pair_embeddings), 4)
        self.assertEqual(len(embeddings.pair_embeddings[0]), 4)
        self.assertEqual(len(embeddings.pair_embeddings[0][0]), EMBED_DIM)

    def test_pairformer_preserves_shapes_and_changes_values(self) -> None:
        fold_input = parse_fold_input({"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]})
        features = build_features(fold_input)
        embeddings = build_embeddings(features)
        output = run_pairformer(embeddings.token_embeddings, embeddings.pair_embeddings, num_blocks=2)

        self.assertEqual(len(output.token_representations), 4)
        self.assertEqual(len(output.token_representations[0]), EMBED_DIM)
        self.assertEqual(len(output.pair_representations), 4)
        self.assertNotEqual(output.token_representations[0], embeddings.token_embeddings[0])

    def test_diffusion_converges_to_target(self) -> None:
        fold_input = parse_fold_input({"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]})
        features = build_features(fold_input)
        target = generate_demo_coordinates(features, seed=3)
        result = run_diffusion(features, seed=3, num_steps=6)

        for actual, expected in zip(result, target):
            self.assertAlmostEqual(actual.x, expected.x, places=6)
            self.assertAlmostEqual(actual.y, expected.y, places=6)
            self.assertAlmostEqual(actual.z, expected.z, places=6)


if __name__ == "__main__":
    unittest.main()
