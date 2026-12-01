# /// script
# requires-python = ">=3.10"
# dependencies = ["gdown>=6.5,<7", "filelock>=3"]
# ///

"""Download the official NAS-Bench-360 datasets into their task directories."""

import argparse
import hashlib
import shutil
import sys
import tarfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import gdown
from filelock import FileLock

from Cosmic.fields import field_type as COSMIC_FIELD_TYPE
from FSD50k.audio_paths import has_manifest_audio


@dataclass(frozen=True)
class Layout:
    """Files that identify and validate an archive's dataset directory."""

    anchor: str
    required: tuple[str, ...]
    entries: tuple[str, ...]
    legacy_subdirectory: str | None = None
    check_contents: Callable[[tuple[Path, ...]], bool] | None = None


@dataclass(frozen=True)
class Download:
    """One official file and its optional archive layout."""

    filename: str
    url: str
    layout: Layout | None = None
    md5: str | None = None


def drive(filename: str, file_id: str, layout: Layout | None = None) -> Download:
    return Download(filename, f"https://drive.google.com/uc?id={file_id}", layout)


def has_cosmic_gal_chunks(folder: str) -> Callable[[tuple[Path, ...]], bool]:
    def check(roots: tuple[Path, ...]) -> bool:
        for root in roots:
            base = root / folder / "f435w"
            if not base.is_dir():
                continue
            for proposal in base.iterdir():
                if not proposal.is_dir():
                    continue
                for visit in proposal.iterdir():
                    if not visit.is_dir() or COSMIC_FIELD_TYPE.get(f"{proposal.name}_{visit.name}") != "GAL":
                        continue
                    if any(nonempty_file(path) for path in visit.glob("*.npy") if path.name != "sky.npy"):
                        return True
        return False

    return check


def cosmic(split: str, file_id: str) -> Download:
    folder = f"npy_{split}"
    return drive(
        f"deepCR.ACS-WFC.{split}.tar",
        file_id,
        Layout(
            f"{folder}/f435w",
            (f"{folder}/f435w/*/*/*.npy",),
            (folder, f"{split}_dirs.npy"),
            check_contents=has_cosmic_gal_chunks(folder),
        ),
    )


# Google Drive file IDs are from https://nb360.ml.cmu.edu/#datasets.
DATASETS = {
    "CIFAR100": (
        Download(
            "cifar-100-python.tar.gz",
            "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-100-python.tar.gz",
            Layout(
                "cifar-100-python/meta",
                ("cifar-100-python/train", "cifar-100-python/test", "cifar-100-python/meta"),
                ("cifar-100-python",),
            ),
            "eb9058c3a382ffc7106e4002c42a8d85",
        ),
    ),
    "Spherical": (drive("s2_cifar100.gz", "1EJbc2n0tYOh0PsbVQ0yyTz58UI3wHFud"),),
    "NinaPro": (
        drive("ninapro_train.npy", "1zcrpm9gPwKk_neZNJ6TygAq8Udmuc4LD"),
        drive("label_train.npy", "1xYd5EqUwxp0wBoIXfFSS6FjjdhVD1z-k"),
        drive("ninapro_val.npy", "1UYMJBh1T8ioLamefI-15QtHrx5yyyDtj"),
        drive("label_val.npy", "1pCRBQjgkx2yyf8K0ReOYmcY1l3BlJgci"),
        drive("ninapro_test.npy", "1rtZvlLnGvK9XSujVyH-faixpvMHLEiSV"),
        drive("label_test.npy", "1-PcyUoOmcFBUexSILpZYndiEioldzxMR"),
    ),
    "FSD50k": (
        drive(
            "audio.zip",
            "1IDOkm7IpFfgByDZNM6daxZaVzVJVBNid",
            Layout(
                "chunks/tr.csv",
                (
                    "chunks/tr.csv", "chunks/val.csv", "chunks/eval.csv", "chunks/lbl_map.json",
                    "dev_22050_chunks/*.wav", "eval_22050_chunks/*.wav",
                ),
                ("chunks", "dev_22050_chunks", "eval_22050_chunks", "noise_22050"),
                legacy_subdirectory="data",
                check_contents=has_manifest_audio,
            ),
        ),
    ),
    "Darcyflow": (
        drive("piececonst_r421_N1024_smooth1.mat", "17anR-H_C7It5sytoNFOk7YmOeeCX11F6"),
        drive("piececonst_r421_N1024_smooth2.mat", "1v0nJs7GMnT2JYfhPuKBm7KyXRSBxMEFW"),
    ),
    "PSICOV": (
        drive(
            "protein.zip",
            "1nBs6qJJPK8qNzsmFo3waPsGzHFHplLMo",
            Layout(
                "deepcov.lst",
                (
                    "deepcov.lst", "psicov.lst",
                    "deepcov/features/*.pkl", "deepcov/distance/*-cb.npy",
                    "psicov/features/*.pkl", "psicov/distance/*-cb.npy",
                ),
                ("deepcov.lst", "psicov.lst", "deepcov", "psicov"),
            ),
        ),
    ),
    "Cosmic": (
        cosmic("train", "1lHsNhPM-73YFdi7V1mkEaa_WyYuz9Waf"),
        cosmic("test", "1Pc6p1r6TdGCFZMOYScINMj65sF0BnSod"),
    ),
    "ECG": (drive("challenge2017.pkl", "1vp41dhFqCAsEBUld8tXfzC1lRiGm27Aq"),),
    "Satellite": (
        drive("satellite_train.npy", "1TB38jKE1njCyo_M4P8iYvNmF6BV4T51f"),
        drive("satellite_test.npy", "1u8iakYN99Vea81ucDGtEYbRkCAR99pDL"),
    ),
    "DeepSEA": (drive("deepsea_filtered.npz", "1wTCnpF91GYA043w8H14Q8riTLJNUGxGJ"),),
}


def nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def has_layout(root: Path, layout: Layout, legacy: Path | None = None) -> bool:
    roots = (root,) if legacy is None else (root, legacy)
    if not all(any(nonempty_file(path) for directory in roots for path in directory.glob(pattern))
               for pattern in layout.required):
        return False
    return layout.check_contents is None or layout.check_contents(roots)


def migrate_legacy_layout(root: Path, legacy: Path, layout: Layout) -> None:
    if not legacy.is_dir() or legacy.is_symlink():
        return
    if not has_layout(root, layout, legacy) and not has_layout(legacy, layout):
        return

    entries = [legacy / name for name in layout.entries
               if (legacy / name).exists() or (legacy / name).is_symlink()]
    for entry in entries:
        destination = root / entry.name
        nonempty_destination = destination.exists() and (
            not entry.is_dir() or not destination.is_dir() or any(destination.iterdir())
        )
        if entry.is_symlink() or destination.is_symlink() or nonempty_destination:
            if has_layout(root, layout):
                return
            raise FileExistsError(f"Cannot move {entry} to conflicting path {destination}")
    for entry in entries:
        destination = root / entry.name
        if destination.is_dir():
            destination.rmdir()
        entry.rename(destination)
    if not any(legacy.iterdir()):
        legacy.rmdir()
    if entries:
        print(f"Moved existing dataset from {legacy} to {root}", flush=True)


def archive_path(root: Path, name: str) -> Path:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe archive member: {name}")
    return root.joinpath(*path.parts)


def unpack(archive: Path, root: Path) -> None:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                archive_path(root, member.filename)
            source.extractall(root)
        return

    with tarfile.open(archive) as source:
        for member in source:
            target = archive_path(root, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as data, target.open("wb") as output:
                    shutil.copyfileobj(data, output)
            else:
                raise ValueError(f"Unsupported tar member: {member.name}")


def find_layout(root: Path, layout: Layout) -> Path:
    anchor = PurePosixPath(layout.anchor)
    count = len(anchor.parts)
    for match in root.rglob(anchor.name):
        if match.parts[-count:] == anchor.parts and has_layout(match.parents[count - 1], layout):
            return match.parents[count - 1]
    raise ValueError(f"Archive is missing the dataset layout at {layout.anchor}")


def install_missing(source: Path, target: Path) -> None:
    if target.is_symlink():
        raise FileExistsError(f"Cannot install over a symlink: {target}")
    if not target.exists():
        source.replace(target)
    elif source.is_dir() and target.is_dir():
        for child in source.iterdir():
            install_missing(child, target / child.name)
    elif source.is_file() and target.is_file():
        if not nonempty_file(target):
            source.replace(target)
    else:
        raise FileExistsError(f"Conflicting dataset path: {target}")


def download_file(download: Download, cached: Path) -> None:
    if not nonempty_file(cached):
        cached.unlink(missing_ok=True)
        print(f"Downloading {download.filename}", flush=True)
        result = gdown.download(url=download.url, output=str(cached), use_cookies=False,
                                resume=True, retries=2, timeout=60)
        if result is None and not nonempty_file(cached):
            raise gdown.DownloadError(f"Download failed or denied: {download.filename}")
    if not nonempty_file(cached):
        raise RuntimeError(f"Download is empty: {download.filename}")
    if download.md5:
        digest = hashlib.md5(usedforsecurity=False)
        with cached.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != download.md5:
            cached.unlink()
            raise ValueError(f"Checksum mismatch: {download.filename}")


def install_download(download: Download, root: Path, cache: Path) -> None:
    layout = download.layout
    if layout and layout.legacy_subdirectory:
        migrate_legacy_layout(root, root / layout.legacy_subdirectory, layout)
    target = root / download.filename
    exists = has_layout(root, layout) if layout else nonempty_file(target)
    if exists or (download.filename == "s2_cifar100.gz" and nonempty_file(root / "s2_cifar100")):
        print(f"Already present: {download.filename}")
        return

    cache.mkdir(exist_ok=True)
    cached = cache / download.filename
    download_file(download, cached)
    if layout is None:
        install_missing(cached, target)
        if cache.is_dir() and not any(cache.iterdir()):
            cache.rmdir()
        return

    print(f"Extracting {download.filename}", flush=True)
    with TemporaryDirectory(dir=cache, prefix="extract-") as directory:
        staging = Path(directory)
        try:
            unpack(cached, staging)
        except (tarfile.ReadError, zipfile.BadZipFile, EOFError):
            cached.unlink()
            raise
        source = find_layout(staging, layout)
        for name in layout.entries:
            entry = source / name
            if entry.exists():
                install_missing(entry, root / name)
    if layout.check_contents is not None and not has_layout(root, layout):
        raise ValueError(f"Installed dataset is incomplete under {root}; check the existing manifests.")
    cached.unlink()
    if cache.is_dir() and not any(cache.iterdir()):
        cache.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", metavar="TASK", nargs="*",
                        help=f"Task names: {', '.join(DATASETS)}. Defaults to all tasks.")
    args = parser.parse_args()
    for task in args.tasks:
        if task != "all" and task not in DATASETS:
            parser.error(f"Unknown task: {task}")
    tasks = DATASETS if not args.tasks or "all" in args.tasks else dict.fromkeys(args.tasks)
    base = Path(__file__).resolve().parent
    failed = False
    for task in tasks:
        root = base / task / "data"
        print(f"[{task}] {root}", flush=True)
        try:
            root.mkdir(exist_ok=True)
            with FileLock(root / ".download.lock"):
                for download in DATASETS[task]:
                    install_download(download, root, root / ".downloads")
        except Exception as error:
            failed = True
            print(f"[{task}] {error}", file=sys.stderr)
            response = getattr(error, "response", None)
            # gdown can reject a resume without exposing the HTTP status.
            if isinstance(error, gdown.DownloadError) or getattr(response, "status_code", None) in (403, 429):
                break
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
