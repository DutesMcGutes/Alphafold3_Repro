# Chapter 03: Pairformer

This chapter builds a tiny, dependency-free stand-in for AlphaFold's Pairformer trunk. It keeps the real architectural shape:

- a token-to-pair update that blends each pair vector with its two owning tokens;
- a triangle update that routes pair (i, j) through every third token k, so evidence can propagate across the whole token graph in one block;
- a pair-to-token update that folds pair information back into each token.

Every learned projection is replaced with plain elementwise averaging, so the block runs on nothing but the standard library. The point is to see the communication pattern, not to reach AlphaFold-level representations.

## Student Task

Open `exercise.py` and study the TODO-annotated sections:

1. Implement the token-to-pair update.
2. Implement the triangle update.
3. Implement the pair-to-token update.
4. Chain them into `run_pairformer`.

Then run:

```bash
python tutorials/03_pairformer/exercise.py
```

To compare against the reference implementation:

```bash
python scripts/generate_test_results.py 03_pairformer
```
