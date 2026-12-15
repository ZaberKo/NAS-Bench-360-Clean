# Task: NAS-Bench-360 Spherical

Classify 60×60 RGB spherically projected CIFAR-100 images into 100 fine-grained classes. Inputs are randomly rotated on the sphere. The classifier must handle arbitrary 3D orientations using each image alone. Metric: 0–1 error (1 − top-1 accuracy), lower is better. Loss: `CrossEntropyLoss`.

## Data

Data root: `./data`, containing the spherical CIFAR-100 pickle archive.

```text
data/
└── s2_cifar100.gz  # the uncompressed s2_cifar100 is also accepted
```

- Splits: `train` = first 40,000 images from the archive's `train` entry, `val` = its last 10,000, `test` = the separate `test` entry (10,000 images).
- Input: `(B, 3, 60, 60)`, cast to float32 at the original pixel scale. Output: `(B, 100)` logits.
