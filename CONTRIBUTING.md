# Contributing

This is meant to stay a readable, educational codebase, so contributions should favor clarity, tests, and clear documentation over cleverness.

## Good First Areas

- Improve input validation messages.
- Add protein examples.
- Expand mmCIF output coverage.
- Add shape tests for feature tensors.
- Write tutorials for the existing vertical slice.

## Protected Weights

Do not commit model weights, converted checkpoints, or files derived from restricted model parameters. Official AlphaFold 3 weights must be obtained directly from Google DeepMind and used only under their terms.

## Development Checks

```bash
python -m unittest discover tests
python scripts/run_demo.py
```
