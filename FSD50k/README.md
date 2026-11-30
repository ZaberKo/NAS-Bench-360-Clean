# Task: NAS-Bench-360 FSD50K

Tag audio clips with up to 200 sound-event labels. Metric: 1 − clip-level macro mean average precision, lower is better. Loss: `BCEWithLogitsLoss`.

## Data

Data root: `./data`, containing audio chunks and their manifests.

```text
data/
└── data/
    ├── chunks/
    │   ├── tr.csv
    │   ├── val.csv
    │   ├── eval.csv
    │   ├── lbl_map.json
    │   └── ...  # WAV paths referenced by the manifests
    └── noise_22050/  # optional background noise
```

- Splits: `tr.csv` → `train`, `val.csv` → `val`, `eval.csv` → `test`. The `ext` column groups chunks from the same clip. Training samples one chunk per clip. Evaluation averages all chunk logits in a clip before applying sigmoid.
- Input: `(B, 1, 96, 101)` float32 log-mel spectrograms from one-second, 22,050 Hz mono audio. Output: `(B, 200)` logits per chunk.
