"""Diffusion-style generator facade for the educational roadmap."""

from __future__ import annotations

from alphafold3_reproduction.features.builder import FeatureBatch
from alphafold3_reproduction.generator.tiny import AtomCoordinate, generate_demo_coordinates
from alphafold3_reproduction.trunk.mini_pairformer import MiniRepresentation


def sample_coordinates(
    features: FeatureBatch,
    representation: MiniRepresentation,
    seed: int = 1,
    steps: int = 8,
) -> tuple[AtomCoordinate, ...]:
    """Generate coordinates through the current demo sampler.

    The signature mirrors a future diffusion sampler: features, learned
    representation, random seed, and denoising steps. The current implementation
    intentionally delegates to deterministic demo coordinates.
    """
    _ = representation
    _ = steps
    return generate_demo_coordinates(features, seed=seed)
