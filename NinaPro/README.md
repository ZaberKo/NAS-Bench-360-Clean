# Task: NAS-Bench-360 NinaPro DB5

Classify electromyography windows into 18 hand-gesture classes. Metric: 0–1 error (1 − top-1 accuracy), lower is better. Loss in the reference training script: multiclass focal loss (gamma 3, alpha 6).

## Data

Data root: `./data`, containing the released arrays and gesture labels.

```text
data/
├── ninapro_{train,val,test}.npy
└── label_{train,val,test}.npy
```

- Splits: use the supplied files directly. There are 2,638 `train`, 659 `val`, and 659 `test` samples.
- Input: `(B, 52, 16)` float32, in time × sensor order. Output: `(B, 18)` logits.
