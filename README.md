# NAS-Bench-360-Clean

Standalone PyTorch references for the ten tasks in [NAS-Bench-360](https://nb360.ml.cmu.edu/). The task folders adapt expert baselines and use dataset split rules from the [upstream benchmark](https://github.com/rtu715/NAS-Bench-360). Each task README documents the data layout, splits, input and output shapes, and evaluation metric.

## Tasks

- [CIFAR-100](CIFAR100/README.md)
- [Spherical CIFAR-100](Spherical/README.md)
- [NinaPro DB5](NinaPro/README.md)
- [FSD50K](FSD50k/README.md)
- [Darcy Flow](Darcyflow/README.md)
- [PSICOV](PSICOV/README.md)
- [Cosmic](Cosmic/README.md)
- [ECG](ECG/README.md)
- [Satellite](Satellite/README.md)
- [DeepSEA](DeepSEA/README.md)

## Run a task

Download the data from the [benchmark website](https://nb360.ml.cmu.edu/#datasets) or the [upstream resources section](https://github.com/rtu715/NAS-Bench-360#resources). Arrange the files according to the task README. For example, with CIFAR-100 under `CIFAR100/data/`:

```bash
cd CIFAR100
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python train.py --data-root data --output-dir outputs/example --epochs 1
```

Each `data.py` exposes `load_split(root, split)` for loading `train`, `val`, or `test` individually. The training scripts use `train` for training and `val` for validation. The `test` split is reserved for final evaluation.

The [prompt template](seed_prompt.md) uses a task folder as a reference for data loading and the train/validation workflow when building a new model independently.

## Acknowledgments

We thank Renbo Tu, Nicholas Roberts, Mikhail Khodak, Junhong Shen, Frederic Sala, and Ameet Talwalkar for releasing [NAS-Bench-360](https://openreview.net/forum?id=xUXTbq6gWsB) (NeurIPS 2022) and its reference implementations.
