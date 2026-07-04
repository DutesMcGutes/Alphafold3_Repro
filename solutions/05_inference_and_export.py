from __future__ import annotations

from pathlib import Path
import importlib.util
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_run_inference():
    exercise_path = ROOT / "tutorials" / "05_inference_and_export" / "exercise.py"
    spec = importlib.util.spec_from_file_location("inference_and_export_exercise", exercise_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load exercise module at {exercise_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_inference


def summarize_inference_and_export(payload: dict, seed: int = 1) -> dict:
    run_inference = _load_run_inference()
    mmcif_text = run_inference(payload, seed=seed)
    atom_lines = [line for line in mmcif_text.splitlines() if line.startswith("ATOM ")]

    return {
        "atom_lines": len(atom_lines),
        "has_header": mmcif_text.startswith("data_"),
        "has_atom_site_loop": "_atom_site.Cartn_x" in mmcif_text,
        "ends_with_terminator": mmcif_text.rstrip("\n").endswith("#"),
    }


def main() -> None:
    payload = json.loads((ROOT / "examples" / "lysozyme.json").read_text(encoding="utf-8"))
    print(json.dumps(summarize_inference_and_export(payload), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
