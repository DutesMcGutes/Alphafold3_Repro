from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
BACKBONE_ATOMS = ("N", "CA", "C", "O")


@dataclass(frozen=True)
class TutorialToken:
    index: int
    chain_id: str
    residue_index: int
    residue_code: str


@dataclass(frozen=True)
class TutorialAtom:
    index: int
    token_index: int
    atom_name: str


def load_payload(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_sequence(sequence: str) -> str:
    """TODO: Normalize a sequence and reject unsupported amino-acid codes."""
    cleaned = "".join(sequence.split()).upper()
    invalid = sorted(set(cleaned) - AMINO_ACIDS)
    if invalid:
        raise ValueError(f"Unsupported amino acid code(s): {', '.join(invalid)}")
    if not cleaned:
        raise ValueError("Protein sequence must not be empty.")
    return cleaned


def build_tokens(payload: dict) -> list[TutorialToken]:
    """TODO: Create one token per residue in each protein chain."""
    tokens: list[TutorialToken] = []
    for entry in payload["sequences"]:
        protein = entry["protein"]
        chain_ids = protein["id"]
        if isinstance(chain_ids, str):
            chain_ids = [chain_ids]
        sequence = validate_sequence(protein["sequence"])
        for chain_id in chain_ids:
            for residue_index, residue_code in enumerate(sequence, start=1):
                tokens.append(
                    TutorialToken(
                        index=len(tokens),
                        chain_id=chain_id,
                        residue_index=residue_index,
                        residue_code=residue_code,
                    )
                )
    return tokens


def build_atoms(tokens: list[TutorialToken]) -> list[TutorialAtom]:
    """TODO: Create demo backbone atoms owned by each token."""
    atoms: list[TutorialAtom] = []
    for token in tokens:
        for atom_name in BACKBONE_ATOMS:
            atoms.append(TutorialAtom(index=len(atoms), token_index=token.index, atom_name=atom_name))
    return atoms


def build_pair_hints(tokens: list[TutorialToken]) -> list[list[float]]:
    """TODO: Encode same-chain residue proximity as a pair matrix."""
    pair_hints: list[list[float]] = []
    for left in tokens:
        row: list[float] = []
        for right in tokens:
            if left.chain_id != right.chain_id:
                row.append(0.0)
            else:
                row.append(1.0 / (1.0 + abs(left.residue_index - right.residue_index)))
        pair_hints.append(row)
    return pair_hints


def main() -> None:
    payload = load_payload(ROOT / "examples" / "lysozyme.json")
    tokens = build_tokens(payload)
    atoms = build_atoms(tokens)
    pair_hints = build_pair_hints(tokens)
    print(f"tokens={len(tokens)} atoms={len(atoms)} pair_shape={len(pair_hints)}x{len(pair_hints[0])}")


if __name__ == "__main__":
    main()

