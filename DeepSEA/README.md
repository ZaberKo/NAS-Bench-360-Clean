# Task: NAS-Bench-360 DeepSEA

Predict 36 binary chromatin-feature labels from a sequence of 1,000 bases. Metric: 1 − macro AUROC across labels with positives and negatives in the evaluated split, lower is better. Loss: `BCEWithLogitsLoss`.

## Data

Data root: `./data`, containing the released arrays in a single archive.

```text
data/
└── deepsea_filtered.npz
```

- Splits: use the supplied `x_train/y_train`, `x_val/y_val`, and `x_test/y_test` arrays directly.
- Input: `(B, 4, 1000)` float32 one-hot tensors after transposing the stored sequence arrays. Output: `(B, 36)` logits.
