"""Load one dataset split for FSD50k."""

import csv
import json
from collections import defaultdict
from functools import lru_cache
from os.path import abspath
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

if __package__:
    from .audio_paths import SPLIT_MANIFESTS, local_audio_path
else:
    from audio_paths import SPLIT_MANIFESTS, local_audio_path


SAMPLE_RATE = 22050


FFT_SIZE = 1920


HOP = 220


@lru_cache
def mel_filter():
    hz_bins = torch.linspace(0, SAMPLE_RATE / 2, FFT_SIZE // 2 + 1)
    mel_max = 2595 * np.log10(1 + (SAMPLE_RATE / 2) / 700)
    points = 700 * (10 ** (torch.linspace(0, mel_max, 98) / 2595) - 1)
    rise = (hz_bins[:, None] - points[:-2]) / (points[1:-1] - points[:-2])
    fall = (points[2:] - hz_bins[:, None]) / (points[2:] - points[1:-1])
    return torch.minimum(rise, fall).clamp_min(0).T


@lru_cache
def analysis_window():
    return torch.hann_window(661)


def read_audio(path, random_crop=False):
    import soundfile as sf

    with sf.SoundFile(path) as source:
        if source.samplerate != SAMPLE_RATE or source.channels != 1 or source.frames <= 0:
            raise ValueError(f"Expected nonempty mono 22,050 Hz audio: {path}")
        if random_crop and source.frames > SAMPLE_RATE:
            offset = int(np.random.randint(0, source.frames - SAMPLE_RATE + 1))
            source.seek(offset)
            values = source.read(SAMPLE_RATE, dtype="float32")
        else:
            values = source.read(SAMPLE_RATE, dtype="float32")
    if values.ndim != 1 or not len(values):
        raise ValueError(f"Expected nonempty mono 22,050 Hz audio: {path}")
    audio = torch.from_numpy(values)
    if len(audio) < SAMPLE_RATE:
        audio = audio.repeat((SAMPLE_RATE + len(audio) - 1) // len(audio))
    return audio[:SAMPLE_RATE]


def spectrogram(audio):
    power = torch.stft(audio, FFT_SIZE, hop_length=HOP, win_length=661,
                       window=analysis_window(), return_complex=True).abs().square()
    log_mel = 10 * (mel_filter() @ power).clamp_min(1e-10).log10()
    log_mel = log_mel.clamp_min(log_mel.max() - 80)
    return (log_mel - log_mel.mean()).unsqueeze(0)


class AudioClips(Dataset):
    def __init__(self, root, manifest, training):
        self.clips = defaultdict(list)
        self.targets = {}
        self.training = training
        self.noise = sorted((root / "noise_22050").rglob("*.wav")) if training else []
        label_map = json.loads(manifest.with_name("lbl_map.json").read_text())
        with manifest.open(newline="") as source:
            for row in csv.DictReader(source):
                clip = row["ext"]
                if clip not in self.targets:
                    label = torch.zeros(len(label_map))
                    for event in row["labels"].split(","):
                        label[label_map[event]] = 1
                    self.targets[clip] = label
                self.clips[clip].append(row["files"])
        self.manifest = manifest
        self.ids = list(self.clips)
        self.root = root

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        clip = self.ids[index]
        entries = self.clips[clip]
        if self.training:
            entries = [entries[np.random.randint(len(entries))]]
        features = []
        for entry in entries:
            audio = read_audio(local_audio_path(self.root, self.manifest, entry))
            spec = spectrogram(audio)
            if self.noise and np.random.random() < 0.75:
                noise = read_audio(self.noise[np.random.randint(len(self.noise))], random_crop=True)
                weight = np.random.uniform(0, 0.5)
                spec = (1 - weight) * spec + weight * spectrogram(noise)
            features.append(spec)
        inputs = features[0] if self.training else torch.stack(features)
        return inputs, self.targets[clip]


def load_split(root, split):
    if split not in SPLIT_MANIFESTS:
        raise ValueError(f"Unknown data split: {split}")
    root = Path(abspath(root))
    filename = SPLIT_MANIFESTS[split]
    manifest = root / "chunks" / filename
    legacy_manifest = root / "data/chunks" / filename
    if (not manifest.is_file() or not manifest.with_name("lbl_map.json").is_file()) and legacy_manifest.is_file():
        root = root / "data"
        manifest = legacy_manifest
    return AudioClips(root, manifest, split == "train")
