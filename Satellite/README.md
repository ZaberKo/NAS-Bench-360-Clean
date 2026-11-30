# Task: NAS-Bench-360 Satellite

Classify land cover from 46-step satellite time series into 24 classes. Metric: 0–1 error (1 − top-1 accuracy), lower is better. Loss: `CrossEntropyLoss`.

## Data

Data root: `./data`, containing the two released NumPy files with `data` and `label` entries.

```text
data/
├── satellite_train.npy
└── satellite_test.npy
```

- Splits: `train` = first 800,000 rows of the training file, `val` = last 100,000, `test` = independent 100,000 rows in the test file.
- Task input: one length-46 float32 series per sample, standardized per series. Labels are remapped from 1–24 to 0–23. Output: `(B, 24)` logits.
