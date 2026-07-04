# Chapter 01: Feature Extraction

This chapter turns an AlphaFold 3-style JSON input into the first set of model-facing records:

- protein chains;
- residue tokens;
- backbone atoms;
- token masks;
- atom masks;
- simple pair relationship hints.

The exercise starts from plain Python dataclasses so students can understand the biological indexing before using PyTorch tensors.

## Student Task

Open `exercise.py` and implement the TODO sections:

1. Parse a protein input payload.
2. Validate the amino-acid sequence.
3. Build residue tokens.
4. Build four demo backbone atoms per residue.
5. Build a pair relationship matrix.

Then run:

```bash
python tutorials/01_feature_extraction/exercise.py
```

To compare against the reference implementation:

```bash
python scripts/generate_test_results.py 01_feature_extraction
```

