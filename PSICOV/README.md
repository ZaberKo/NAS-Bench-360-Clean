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
- Input: `(B, 57, 128, 128)` float32 pairwise feature crops during `train` (with targets `(B, 128, 128)` capped at 16 Å). For `val` and `test`, `load_split` yields variable-size `(57, L+10, L+10)` inputs and unclipped `(L+10, L+10)` targets (5-pixel outer padding), evaluated one protein at a time (`EVAL_BATCH_SIZE = 1`). Output: `(B, 128, 128)` distances per tile. Evaluation tiles the full feature maps and symmetrizes predictions before scoring.
