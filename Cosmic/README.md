# Task: NAS-Bench-360 Cosmic

Identify pixels contaminated by cosmic rays in Hubble Space Telescope images. Metric: 1 − exact pixel AUROC on valid pixels, lower is better. Loss: binary cross entropy with logits, masked to valid pixels.

## Data

Data root: `./data`, containing F435W GAL image stamps and optional ordered path lists.

```text
data/
├── npy_train/f435w/{proposal}/{visit}/*.npy
├── npy_test/f435w/{proposal}/{visit}/*.npy
├── train_dirs.npy  # optional ordered file list
└── test_dirs.npy   # optional ordered file list
```

- Splits: `train` = first 90% of the ordered training list, `val` = remaining 10%, `test` = independent test list. If the lists are absent, the loader derives them in memory in sorted path order.
- Input: `(B, 1, 128, 128)` float32 center crops (with random sky-level augmentation during `train` when `sky.npy` is present; disabled for `val` and `test`). Output: `(B, 128, 128)` pixel logits. Each stamp contains an image, a binary mask, and an optional ignore mask; ignored pixels are encoded as `-1` in targets and excluded from loss and scoring.
