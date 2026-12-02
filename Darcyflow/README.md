# Task: NAS-Bench-360 Darcy Flow

Predict the solution field of the Darcy equation from a permeability coefficient field. Metric: mean per-sample relative L2 error in physical units, lower is better. The reference training script sums per-sample relative L2 errors within each batch before backpropagation.

## Data

Data root: `./data`, containing the coefficient and solution arrays in two MATLAB files.

```text
data/
├── piececonst_r421_N1024_smooth1.mat
└── piececonst_r421_N1024_smooth2.mat
```

- Splits: use `coeff` and `sol` at indices `[0:900]` for `train` and `[900:1000]` for `val` in `smooth1`. Use `[0:100]` in `smooth2` for `test`.
- Input: `(B, 85, 85, 1)` float32 coefficient fields. The loader takes every fifth point of the original 421×421 grid. `DarcyFNO` normalizes coefficients and denormalizes solutions internally using training statistics. Targets are `(B, 85, 85)` solution fields in physical units; models may output `(B, 85, 85)` or `(B, 85, 85, 1)`.
