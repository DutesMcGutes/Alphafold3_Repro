# Input Format

AlphaFold3 Reproduction accepts an AlphaFold 3-style JSON shape:

```json
{
  "name": "example",
  "sequences": [
    {
      "protein": {
        "id": "A",
        "sequence": "ACDE"
      }
    }
  ],
  "modelSeeds": [1],
  "dialect": "alphafold3",
  "version": 1
}
```

Current support is protein-only. Ligands, RNA, DNA, templates, and MSA features are planned.
