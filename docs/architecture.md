# Architecture

AlphaFold3 Reproduction is organized as a pipeline rather than a monolithic model:

1. `io`: parse AF3-style JSON into typed entities.
2. `chem`: provide residue and atom vocabularies.
3. `features`: convert entities into token, atom, pair, and mask features.
4. `trunk`: Pairformer-like representation learning modules.
5. `generator`: coordinate generation, starting with a deterministic demo generator and later diffusion.
6. `confidence`: confidence heads and output scores.
7. `export`: mmCIF/ModelCIF writers.

The current implementation covers a full runnable vertical slice: input parsing, featurization, embeddings, a tiny dependency-free Pairformer-style trunk, and a tiny diffusion-style sampler all chain together into mmCIF output (see Chapter 05). None of these are trained -- the trunk uses fixed elementwise averaging instead of learned attention, and the diffusion sampler denoises toward the deterministic demo coordinates instead of a learned prediction. They exist to teach the architecture's data flow and communication pattern, not to produce AlphaFold 3-quality structures.
