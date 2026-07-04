# Chapter 05: Inference and Export

This chapter wires every previous chapter into one end-to-end prediction:

```text
AF3-style JSON -> tokens/atoms (01) -> embeddings (02) -> trunk representation (03) -> coordinates (04) -> mmCIF (05)
```

The trunk representation from Chapter 03 is not yet consumed by the diffusion sampler from Chapter 04 -- that hand-off is the natural next step once a trained model exists. This chapter is about the plumbing: proving the whole pipeline runs shape-correctly from input to output file.

## Student Task

Open `exercise.py` and study `run_inference`, which chains the five stages together. Then run:

```bash
python tutorials/05_inference_and_export/exercise.py
```

This writes `examples/outputs/lysozyme_full_pipeline.cif`.

To compare against the reference implementation:

```bash
python scripts/generate_test_results.py 05_inference_and_export
```
