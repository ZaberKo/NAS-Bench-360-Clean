# Task: NAS-Bench-360 ECG

Classify each ECG recording into four rhythm categories. Metric: 1 − recording-level macro F1 after majority vote over its windows, lower is better. Loss: `CrossEntropyLoss`.

## Data

Data root: `./data`, containing the preprocessed PhysioNet Challenge 2017 recordings.

```text
data/
└── challenge2017.pkl
```

- Splits: partition the original recordings approximately 80/10/10 into `train`, `val`, and `test`. First hold out 20%, then split that portion in half. Both shuffles use random state 0. Normalize and window recordings within each split.
- Input: `(B, 1, 1000)` float32 ECG windows. Training uses strides of 500, 83, 250, and 25 samples for `N`, `A`, `O`, and `~`, respectively.
- Evaluation uses a fixed stride of 25 samples for both `val` and `test` so window selection is independent of the true label. This replaces the original benchmark's class-dependent evaluation stride.
- Output: `(B, 4)` logits per window. Evaluation groups windows by recording ID.
- Training uses 32 windows per batch (`--batch-size`) and validation uses 256 (`--eval-batch-size`) by default. For final evaluation, use the same evaluation batch size and keep the last partial batch.
