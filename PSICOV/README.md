# Task: NAS-Bench-360 PSICOV / DeepCov

Predict Cβ distances between pairs of protein residues. Metric: mean per-protein absolute error for pairs at a true distance of at most 8 Å and a sequence separation of at least 24 residues, lower is better. Loss in the reference training script: log-cosh.

## Data

Data root: `./data`, containing the DeepCov and PSICOV protein lists, features and distance maps.

```text
data/
├── deepcov.lst
├── psicov.lst
└── {deepcov,psicov}/
    ├── features/{id}.pkl
    └── distance/{id}-cb.npy
```

- Splits: `train` = DeepCov IDs after the first 100 entries, `val` = first 100 DeepCov IDs, `test` = IDs in `psicov.lst`.
- Input: `(B, 57, 128, 128)` float32 pairwise feature crops. Output: `(B, 128, 128)` distances. Training targets are capped at 16 Å. Evaluation tiles the full feature maps and symmetrizes predictions before scoring.
