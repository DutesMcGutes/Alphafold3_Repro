# AlphaFold3 Reproduction

This is a from-scratch, educational walkthrough of an AlphaFold 3-style pipeline, written in plain, PyTorch-ready Python. The goal was to actually understand how the pieces fit together — input parsing, featurization, embeddings, a Pairformer-style trunk, a diffusion-style sampler, and mmCIF export — instead of just reading the paper and nodding along.

Right now it's a full but intentionally small vertical slice:

```text
AF3-style JSON -> biomolecular features -> demo coordinate generator -> mmCIF output
```

One thing to be upfront about: there are no real AlphaFold 3 weights in here, and this won't give you AlphaFold 3-level predictions. If you want the official weights, get them directly from Google DeepMind and follow their terms.

## Why this exists

Most AF3-adjacent projects fall into one of two camps: official, production-grade inference code, or scattered notebooks that explain one piece in isolation. This tries to sit in between — readable enough to actually learn from, structured enough that you could build on it, and honest about what it can't do yet.

## What's here

- an AF3-style JSON parser for protein chains
- a feature builder for chains, residues, tokens, and atom masks
- deterministic token and pair embeddings (vocabulary lookup + sinusoidal positional encoding)
- a tiny, dependency-free Pairformer-style trunk (token-to-pair, triangle, and pair-to-token updates)
- a tiny diffusion-style coordinate sampler (noise schedule, forward noise, reverse denoising)
- a deterministic demo coordinate generator
- a minimal mmCIF writer
- an end-to-end pipeline chaining all five stages together
- a runnable demo script and a full test suite
- five complete tutorial chapters, each with a working exercise and a reference solution

What's not here yet: confidence heads, an official DeepMind weight-conversion path, and ligand/DNA/RNA/template/MSA feature pipelines. Those are the natural next steps, not oversights.

## Quickstart

From the repo root:

```bash
python scripts/run_demo.py
```

That writes `examples/outputs/lysozyme_demo.cif`. To run the tests:

```bash
python -m unittest discover tests
```

Everything here runs on the Python standard library — no torch, no numpy, nothing to install first. The package itself is named `alphafold3_reproduction`.

## Working through the tutorials

Start with chapter one:

```bash
python tutorials/01_feature_extraction/exercise.py
python scripts/generate_test_results.py 01_feature_extraction
```

All five chapters are done:

| Chapter | Topic | Status |
| --- | --- | --- |
| 01 | Feature extraction | Ready |
| 02 | Input embedding | Ready |
| 03 | Pairformer | Ready |
| 04 | Diffusion | Ready |
| 05 | Inference and export | Ready |

Each chapter has its own README with the real walkthrough — this top-level one is just the map.

## Example input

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

## Weight policy

No model weights live in this repo, and none ever will. If you want to experiment with official AlphaFold 3 weights, get them directly from Google DeepMind and follow their license. Any future compatibility code here will be an adapter only — it won't ship or redistribute weights itself.

## Before you read too much into the output

Check [docs/model-card.md](docs/model-card.md) and [docs/limitations.md](docs/limitations.md) first. Short version: the pipeline runs end to end, but nothing in it is trained yet.

## Sources and inspiration

- Google DeepMind's AlphaFold 3 inference pipeline: https://github.com/google-deepmind/alphafold3
