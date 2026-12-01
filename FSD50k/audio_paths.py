"""Resolve FSD50K manifest paths without training dependencies."""

import csv
from itertools import chain
from os.path import abspath
from pathlib import Path
from stat import S_ISREG


SPLIT_MANIFESTS = {"train": "tr.csv", "val": "val.csv", "test": "eval.csv"}


def local_audio_path(root: Path, manifest: Path, entry: str) -> Path:
    root = Path(abspath(root))
    stored = Path(entry)
    if "data" in stored.parts:
        data_index = len(stored.parts) - 1 - stored.parts[::-1].index("data")
        stored = Path(*stored.parts[data_index + 1:])
    candidates = [stored] if stored.is_absolute() else []
    if stored.is_absolute():
        if len(stored.parts) >= 2:
            parent_relative = Path(*stored.parts[-2:])
            candidates.extend((root / parent_relative, manifest.parent / parent_relative))
        candidates.extend((root / stored.name, manifest.parent / stored.name))
    else:
        candidates.extend((root / stored, manifest.parent / stored))
    for path in candidates:
        candidate = Path(abspath(path))
        if not candidate.is_relative_to(root):
            continue
        try:
            status = candidate.stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        if S_ISREG(status.st_mode) and status.st_size > 0:
            return candidate
    raise FileNotFoundError(f"Cannot resolve {entry} from {manifest} under {root}.")


def has_audio_entry(roots: tuple[Path, ...], name: str, entry: str) -> bool:
    for root in roots:
        try:
            local_audio_path(root, root / "chunks" / name, entry)
        except FileNotFoundError:
            continue
        return True
    return False


def has_manifest_audio(roots: tuple[Path, ...]) -> bool:
    for name in SPLIT_MANIFESTS.values():
        candidates = (root / "chunks" / name for root in roots)
        manifest = next((path for path in candidates if path.is_file() and path.stat().st_size), None)
        if manifest is None:
            return False
        with manifest.open(newline="") as source:
            rows = csv.DictReader(source)
            first = next(rows, None)
            if first is None or not all(
                row.get("files") and has_audio_entry(roots, name, row["files"])
                for row in chain((first,), rows)
            ):
                return False
    return True
