# Task: NAS-Bench-360 CIFAR-100

Classify 32×32 RGB images into 100 fine-grained classes. Metric: 0–1 error (1 − top-1 accuracy), lower is better. Loss: `CrossEntropyLoss`.

## Data

Data root: `./data`, containing the extracted CIFAR-100 Python archive.

```text
data/cifar-100-python/
├── train
├── test
└── meta
```

- Splits: `train` = first 40,000 samples in the original training file, `val` = last 10,000, `test` = 10,000 samples from the separate test file.
- Input: `(B, 3, 32, 32)` float32 RGB tensors, normalized per channel. Output: `(B, 100)` logits.
