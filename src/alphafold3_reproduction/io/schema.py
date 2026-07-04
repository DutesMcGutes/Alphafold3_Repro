"""AF3-style JSON input parsing."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from alphafold3_reproduction.chem.residues import validate_protein_sequence


@dataclass(frozen=True)
class ProteinEntity:
    chain_id: str
    sequence: str


@dataclass(frozen=True)
class FoldInput:
    name: str
    proteins: tuple[ProteinEntity, ...]
    model_seeds: tuple[int, ...]
    dialect: str = "alphafold3"
    version: int = 1

    @property
    def residue_count(self) -> int:
        return sum(len(protein.sequence) for protein in self.proteins)


def load_fold_input(path: str | Path) -> FoldInput:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return parse_fold_input(payload)


def parse_fold_input(payload: dict[str, Any]) -> FoldInput:
    name = str(payload.get("name") or "alphafold3_reproduction_prediction")
    dialect = str(payload.get("dialect") or "alphafold3")
    version = int(payload.get("version") or 1)
    model_seeds = tuple(int(seed) for seed in payload.get("modelSeeds", [1]))

    raw_sequences = payload.get("sequences")
    if not isinstance(raw_sequences, list) or not raw_sequences:
        raise ValueError("Input must include a non-empty 'sequences' list.")

    proteins: list[ProteinEntity] = []
    for entry in raw_sequences:
        if not isinstance(entry, dict) or "protein" not in entry:
            raise ValueError("Only protein sequence entries are currently supported.")
        protein = entry["protein"]
        chain_ids = protein.get("id")
        sequence = validate_protein_sequence(str(protein.get("sequence") or ""))

        if isinstance(chain_ids, str):
            normalized_chain_ids = [chain_ids]
        elif isinstance(chain_ids, list) and chain_ids:
            normalized_chain_ids = [str(chain_id) for chain_id in chain_ids]
        else:
            raise ValueError("Protein entry must include 'id' as a string or non-empty list.")

        for chain_id in normalized_chain_ids:
            proteins.append(ProteinEntity(chain_id=chain_id, sequence=sequence))

    return FoldInput(
        name=name,
        proteins=tuple(proteins),
        model_seeds=model_seeds,
        dialect=dialect,
        version=version,
    )
