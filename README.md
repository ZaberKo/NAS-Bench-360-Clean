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

## Citation

If you use this repository, cite the original NAS-Bench-360 paper ([NeurIPS 2022 proceedings](https://papers.neurips.cc/paper_files/paper/2022/hash/506630e4a43bb9d64a49f98b9ba934e9-Abstract-Datasets_and_Benchmarks.html)).

```bibtex
@inproceedings{tu2022nasbench,
  title = {{NAS}-Bench-360: Benchmarking Neural Architecture Search on Diverse Tasks},
  author = {Renbo Tu and Nicholas Roberts and Mikhail Khodak and Junhong Shen and Frederic Sala and Ameet Talwalkar},
  booktitle = {Thirty-sixth Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
  year = {2022},
  url = {https://openreview.net/forum?id=xUXTbq6gWsB}
}
```

## Licensing

The [upstream NAS-Bench-360 license](LICENSE-NAS-BENCH-360) and the license notices in the individual task directories apply to the respective adapted code. Refer to the benchmark website for the dataset terms.
