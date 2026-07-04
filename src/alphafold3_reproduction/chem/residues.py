"""Small residue and atom vocabulary for the demo pipeline."""

STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")

BACKBONE_ATOMS = ("N", "CA", "C", "O")

THREE_LETTER_CODES = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}


def validate_protein_sequence(sequence: str) -> str:
    cleaned = "".join(sequence.split()).upper()
    invalid = sorted(set(cleaned) - STANDARD_AMINO_ACIDS)
    if invalid:
        raise ValueError(f"Unsupported amino acid code(s): {', '.join(invalid)}")
    if not cleaned:
        raise ValueError("Protein sequence must not be empty.")
    return cleaned

