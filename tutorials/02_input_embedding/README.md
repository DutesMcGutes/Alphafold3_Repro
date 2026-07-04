# Chapter 02: Input Embedding

This chapter turns the tokens from Chapter 01 into fixed-size vectors:

- a deterministic per-amino-acid vocabulary embedding;
- sinusoidal positional encoding, the same construction used in the original Transformer paper;
- token embeddings built by combining the two;
- pair embeddings that encode same-chain relative position.

There are no learned weights yet: every vector comes from a fixed formula, so the shapes and values are fully reproducible before any training exists.

## Student Task

Open `exercise.py` and study the TODO-annotated sections:

1. Build a sinusoidal position encoding.
2. Build a deterministic per-residue vocabulary embedding.
3. Combine both into a token embedding.
4. Build a relative-position pair embedding.

Then run:

```bash
python tutorials/02_input_embedding/exercise.py
```

To compare against the reference implementation:

```bash
python scripts/generate_test_results.py 02_input_embedding
```

