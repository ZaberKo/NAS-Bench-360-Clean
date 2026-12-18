# NAS-Bench-360-Clean

The ten standalone PyTorch projects adapt expert baselines from [NAS-Bench-360](https://nb360.ml.cmu.edu/) and serve as references for generating seeds for [pi-evoresearch](https://github.com/ZaberKo/pi-evoresearch) experiments. They use the dataset splits from the [upstream benchmark](https://github.com/rtu715/NAS-Bench-360). Each task README documents the data layout, splits, input and output shapes, and evaluation metric.

## Download datasets

From the repository root, download all ten datasets with one command.

```bash
uv run download_datasets.py
```

The downloader places the files in each task's `data/` directory. To download a subset, pass task names, for example `uv run download_datasets.py CIFAR100 NinaPro`. Allow disk space for both the archives and the extracted files. The FSD50K archive alone is about 24 GiB. See the [benchmark website](https://nb360.ml.cmu.edu/#datasets) for the original sources.

Downloads use one HTTP connection at a time. Rerun the same command to resume an interrupted download when the server supports it. If Google Drive denies or rate-limits a request, the downloader stops and keeps the partial file.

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

After downloading the data, run CIFAR-100 from the repository root.

```bash
cd CIFAR100
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python train.py --data-root data --epochs 1
```

Each `data.py` exposes `load_split(root, split)` for loading `train`, `val`, or `test` individually. The training scripts train on `train`, validate on `val`, print per-epoch metrics, and write `train.jsonl` and the best `checkpoint.pt` under `--output-dir` (default `outputs/`). The `test` split is reserved for final evaluation.

Use `--batch-size` for training and `--eval-batch-size` for validation. FSD50k and PSICOV accept only `--batch-size` for training and evaluate one variable-length example at a time. Validation includes the final partial batch.

## Seeds

[Download the 11 seed projects](https://github.com/ZaberKo/NAS-Bench-360-Clean/releases/download/seeds-v2/nas-bench-360-seeds-v2.txz) · [Release notes and commit IDs](https://github.com/ZaberKo/NAS-Bench-360-Clean/releases/tag/seeds-v2)

Extract the `seeds-v2` archive into an empty directory. Each project under `seeds/` includes its own Git history, README, and `uv.lock`. Download the datasets separately using the command above.

The [seed workflow](seeds/README.md) uses the [shared prompt](seed_prompt.md) for eight tasks, the [1D prompt](seed_prompt_1d.md) for ECG and NinaPro, and the [ViT prompt](seed_prompt_spherical_vit.md) for the additional `Spherical_ViT` project.

## Acknowledgments

We thank Renbo Tu, Nicholas Roberts, Mikhail Khodak, Junhong Shen, Frederic Sala, and Ameet Talwalkar for releasing [NAS-Bench-360](https://openreview.net/forum?id=xUXTbq6gWsB) (NeurIPS 2022) and its reference implementations.
