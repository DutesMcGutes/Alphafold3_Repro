from __future__ import annotations

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alphafold3_reproduction.features.builder import build_features
from alphafold3_reproduction.generator.diffusion import noise_schedule, run_diffusion
from alphafold3_reproduction.generator.tiny import generate_demo_coordinates
from alphafold3_reproduction.io.schema import parse_fold_input


def summarize_diffusion(payload: dict, seed: int = 1, num_steps: int = 8) -> dict:
    fold_input = parse_fold_input(payload)
    features = build_features(fold_input)
    target = generate_demo_coordinates(features, seed=seed)
    result = run_diffusion(features, seed=seed, num_steps=num_steps)

    max_error = max(
        abs(r.x - t.x) + abs(r.y - t.y) + abs(r.z - t.z) for r, t in zip(result, target)
    )

    return {
        "atoms": len(result),
        "num_steps": num_steps,
        "schedule_first": round(noise_schedule(num_steps)[0], 4),
        "schedule_last": round(noise_schedule(num_steps)[-1], 4),
        "max_error_after_denoising": round(max_error, 6),
        "final_atom_0_rounded": [round(result[0].x, 4), round(result[0].y, 4), round(result[0].z, 4)],
    }


def main() -> None:
    payload = json.loads((ROOT / "examples" / "lysozyme.json").read_text(encoding="utf-8"))
    print(json.dumps(summarize_diffusion(payload), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
