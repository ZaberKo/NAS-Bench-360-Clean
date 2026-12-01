# Task: NAS-Bench-360 FSD50K

Tag audio clips with up to 200 sound-event labels. Metric: 1 − clip-level macro mean average precision, lower is better. Loss: `BCEWithLogitsLoss`.

## Data

Data root: `./data`, containing audio chunks and their manifests.

```text
data/
├── chunks/
│   ├── tr.csv
│   ├── val.csv
│   ├── eval.csv
│   └── lbl_map.json
├── dev_22050_chunks/  # WAV files referenced by tr.csv and val.csv
├── eval_22050_chunks/ # WAV files referenced by eval.csv
└── noise_22050/  # optional background noise
```

For an existing `data/data/` installation, run `uv run download_datasets.py FSD50k` from the repository root to move the files into this layout.

- Splits: `tr.csv` → `train` (36,796 clips), `val.csv` → `val` (4,170 clips), `eval.csv` → `test` (10,231 clips). The `ext` column groups chunks from the same clip. Training samples one chunk per clip (and mixes random 1-second log-mel background clips from `noise_22050/` when present). For `val` and `test`, `load_split` returns variable-length `(K, 1, 96, 101)` chunk stacks evaluated one clip at a time (`EVAL_BATCH_SIZE = 1`), averaging all chunk logits in a clip before applying sigmoid.
- Input: `(B, 1, 96, 101)` float32 log-mel spectrograms from one-second, 22,050 Hz mono audio. Output: `(B, 200)` logits per chunk.
