# AlphaFold3 Reproduction

AlphaFold3 Reproduction is an educational, PyTorch-ready teaching repo for the AlphaFold 3 style inference pipeline.

The project is designed to be readable, runnable, and extensible. The first release is intentionally a demo-functional vertical slice:

```text
AF3-style JSON -> biomolecular features -> demo coordinate generator -> mmCIF output
```

It does not include AlphaFold 3 model weights and does not claim AlphaFold 3 prediction accuracy. Official AlphaFold 3 weights must be obtained directly from Google DeepMind and used only under their terms.

## Why This Exists

Most AF3-style projects are either official inference code, production-scale model repos, or educational notebooks. AlphaFold3 Reproduction aims to sit in the middle:

- clean enough for students to follow;
- structured enough for open-source contributors;
- honest enough about weights, data, and limitations;
- useful enough to become a real AF3-style research scaffold.

## Current Status

Implemented:

- AF3-style input JSON parser for protein chains.
- Feature builder for chain, residue, token, and atom masks.
- Deterministic per-residue token and pair embeddings (vocabulary + sinusoidal positional encoding).
- A tiny, dependency-free Pairformer-style trunk (token-to-pair, triangle, pair-to-token updates).
- A tiny diffusion-style coordinate sampler (noise schedule, forward noise, reverse denoising).
- Deterministic demo coordinate generator.
- Minimal mmCIF writer.
- An end-to-end pipeline chaining all five stages together.
- Runnable demo script and tests.
- Chapter-based teaching structure with exercises and solutions, all five chapters complete.

Planned:

- Confidence heads.
- Optional authorized DeepMind weight conversion path.
- Visual notebooks.

Not implemented:

- AlphaFold 3-quality prediction.
- Official weight loading.
- Ligand, DNA, RNA, template, or MSA feature pipelines.

## Quickstart

Run the demo from the repo root:

```bash
python scripts/run_demo.py
```

This writes:

```text
examples/outputs/lysozyme_demo.cif
```

Run tests:

```bash
python -m unittest discover tests
```

The current demo depends only on the Python standard library.

The Python import package is named `alphafold3_reproduction`.

## Working Through The Tutorials

Start here:

```bash
python tutorials/01_feature_extraction/exercise.py
python scripts/generate_test_results.py 01_feature_extraction
```

Chapter progress:

| Chapter | Topic | Status |
| --- | --- | --- |
| 01 | Feature extraction | Ready |
| 02 | Input embedding | Ready |
| 03 | Pairformer | Ready |
| 04 | Diffusion | Ready |
| 05 | Inference and export | Ready |

## Example Input

```json
{
  "name": "lysozyme_demo",
  "sequences": [
    {
      "protein": {
        "id": "A",
        "sequence": "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSR"
      }
    }
  ],
  "modelSeeds": [1],
  "dialect": "alphafold3",
  "version": 1
}
```

## Weight Policy

This repository does not distribute model weights.

Users who want to experiment with official AlphaFold 3 weights must obtain them directly from Google DeepMind and follow the relevant terms. Any future compatibility code in this repository will be an adapter only; it will not include or redistribute weights.

## Project Roadmap

See [docs/model-card.md](docs/model-card.md) and [docs/limitations.md](docs/limitations.md) before interpreting outputs.

## Sources and Inspiration

- Google DeepMind AlphaFold 3 inference pipeline: https://github.com/google-deepmind/alphafold3
- Kilian Mandon's AlphaFold3 PyTorch implementation: https://github.com/kilianmandon/alphafold3-pytorch
- Kilian Mandon's AlphaFold3 Decoded tutorials: https://github.com/kilianmandon/alphafold3-decoded
- Protenix: https://github.com/bytedance/Protenix
- Boltz: https://github.com/jwohlwend/boltz
