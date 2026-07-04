# Model Card

## Model Summary

AlphaFold3 Reproduction currently ships with a deterministic demo generator. It is not a trained biomolecular structure prediction model.

## Intended Use

- Education.
- Software pipeline testing.
- Demonstrating AF3-style input, feature, generation, and export stages.

## Out-of-Scope Use

- Clinical use.
- Drug discovery decisions.
- Experimental design.
- Claims of AlphaFold 3-level accuracy.

## Weights

No protected AlphaFold 3 weights are included. Future compatibility utilities will require users to provide locally authorized weights obtained directly from Google DeepMind.

## Limitations

The demo generator creates plausible-looking backbone traces but does not model physics, sequence coevolution, templates, ligand chemistry, or learned structure distributions.
