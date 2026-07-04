# Chapter 04: Diffusion

This chapter implements the shape of a diffusion coordinate sampler: a noise schedule, a forward noising step, and a reverse denoising loop. There is no trained denoiser yet, so the deterministic demo coordinates from Chapter 01's generator stand in for "what a trained model would predict." The loop is otherwise the real thing: start from noise, and take smaller and smaller corrective steps until the schedule reaches zero.

## Student Task

Open `exercise.py` and study the TODO-annotated sections:

1. Build a noise schedule that shrinks from `sigma_max` toward zero.
2. Implement the forward noising step.
3. Implement a single reverse denoising step.
4. Chain them into `run_diffusion`.

Then run:

```bash
python tutorials/04_diffusion/exercise.py
```

You should see the error between the denoised result and the target shrink to (numerically) zero, since the schedule's last step has no noise left to remove.

To compare against the reference implementation:

```bash
python scripts/generate_test_results.py 04_diffusion
```
