"""Acquire the four Phase 10 datasets without adding dataset files to Git.

Downloads resume with HTTP Range when supported. Archive extraction is guarded
against paths escaping the configured destination. Existing completed archives
are validated and reused; raw files stay in data/raw.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import requests


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS: dict[str, dict[str, Any]] = {
    "cifar10": {
        "root": "data/raw/images/cifar10",
        "files": [{
            "url": "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz",
            "name": "cifar-10-python.tar.gz",
            "size": 170498071,
            "md5": "c58f30108f718f92721af3b95e74349a",
            "archive": "tar.gz",
        }],
        "expected": ["data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4", "data_batch_5", "test_batch"],
        "version": "official Python archive",
        "peak_space_bytes": 400_000_000,
    },
    "ag_news": {
        "root": "data/raw/text/ag_news",
        "source_revision": "4efd5262b756aee7a12710ca78c74aa258660063",
        "files": [
            {"url": "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/4efd5262b756aee7a12710ca78c74aa258660063/default/train/0000.parquet", "name": "train-00000-of-00001.parquet", "archive": None},
            {"url": "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/4efd5262b756aee7a12710ca78c74aa258660063/default/test/0000.parquet", "name": "test-00000-of-00001.parquet", "archive": None},
        ],
        "expected": ["train-00000-of-00001.parquet", "test-00000-of-00001.parquet"],
        "version": "Hugging Face Parquet conversion of fancyzhx/ag_news; source revision recorded in acquisition manifest",
        "peak_space_bytes": 300_000_000,
    },
    "speech_commands": {
        "root": "data/raw/audio/speech_commands",
        "files": [{
            "url": "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
            "name": "speech_commands_v0.02.tar.gz",
            "size": 2428923189,
            "archive": "tar.gz",
        }],
        "expected": ["validation_list.txt", "testing_list.txt"],
        "version": "v0.02",
        "peak_space_bytes": 6_000_000_000,
    },
    "ucf101": {
        "root": "data/raw/videos/ucf101",
        "files": [
            {"url": "https://www.crcv.ucf.edu/datasets/human-actions/ucf101/UCF101.rar", "name": "UCF101.rar", "size": 6932971618, "archive": "rar"},
            {"url": "https://www.crcv.ucf.edu/wp-content/uploads/2019/03/UCF101TrainTestSplits-RecognitionTask.zip", "name": "UCF101TrainTestSplits-RecognitionTask.zip", "size": 113943, "archive": "zip"},
        ],
        "expected": ["ApplyEyeMakeup", "classInd.txt", "trainlist01.txt", "testlist01.txt"],
        "version": "official UCF101 videos and recognition split lists",
        "peak_space_bytes": 15_000_000_000,
    },
}


class AcquisitionError(RuntimeError):
    """An acquisition, integrity, or layout validation failure."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path, expected_size: int | None = None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    try:
        with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
            if offset and response.status_code != 206:
                partial.unlink(missing_ok=True)
                offset = 0
                response.close()
                with requests.get(url, stream=True, timeout=(30, 120)) as restarted:
                    restarted.raise_for_status()
                    with partial.open("wb") as output:
                        for block in restarted.iter_content(1024 * 1024):
                            if block:
                                output.write(block)
            else:
                response.raise_for_status()
                mode = "ab" if offset else "wb"
                with partial.open(mode) as output:
                    next_log = ((offset // (256 * 1024 * 1024)) + 1) * (256 * 1024 * 1024)
                    received = offset
                    for block in response.iter_content(1024 * 1024):
                        if block:
                            output.write(block)
                            received += len(block)
                            if received >= next_log:
                                total = expected_size or response.headers.get("Content-Length")
                                suffix = f" / {int(total):,}" if total and str(total).isdigit() else ""
                                print(f"  {destination.name}: {received:,}{suffix} bytes", flush=True)
                                next_log += 256 * 1024 * 1024
    except requests.RequestException as exc:
        raise AcquisitionError(f"Download failed for {url}: {exc}") from exc
    if expected_size is not None and partial.stat().st_size != expected_size:
        raise AcquisitionError(
            f"Downloaded size mismatch for {destination.name}: expected {expected_size}, got {partial.stat().st_size}. "
            "The .part file is retained for resume."
        )
    os.replace(partial, destination)


def _safe_target(root: Path, member: str) -> Path:
    path = PurePosixPath(member)
    windows_path = PureWindowsPath(member)
    if path.is_absolute() or windows_path.is_absolute() or windows_path.drive or ".." in path.parts:
        raise AcquisitionError(f"Unsafe archive member path: {member!r}")
    target = (root / Path(*path.parts)).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError as exc:
        raise AcquisitionError(f"Archive member escapes extraction root: {member!r}") from exc
    return target


def _extract(archive: Path, destination: Path, kind: str) -> None:
    if kind == "tar.gz":
        with tarfile.open(archive, "r:gz") as source:
            members = source.getmembers()
            for member in members:
                _safe_target(destination, member.name)
                if member.issym() or member.islnk() or member.isdev():
                    raise AcquisitionError(f"Unsupported link/device in tar archive: {member.name}")
            source.extractall(destination, members=members, filter="data")
    elif kind == "zip":
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                _safe_target(destination, member.filename)
                mode = (member.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise AcquisitionError(f"Unsupported symlink in zip archive: {member.filename}")
            source.extractall(destination)
    elif kind == "rar":
        executable = shutil.which("7z") or shutil.which("7zz")
        if executable is None:
            candidates = (
                Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "7-Zip" / "7z.exe",
                Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "7-Zip" / "7z.exe",
            )
            executable = next((str(path) for path in candidates if path.is_file()), None)
        if not executable:
            raise AcquisitionError("UCF101 RAR extraction requires 7-Zip (7z/7zz on PATH).")
        destination.mkdir(parents=True, exist_ok=True)
        subprocess.run([executable, "x", "-y", f"-o{destination}", str(archive)], check=True)
    elif kind is None:
        return
    else:
        raise AcquisitionError(f"Unknown archive kind: {kind}")


def _record_path(name: str) -> Path:
    path = REPO_ROOT / "data" / "manifests" / f"acquisition_{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def acquire(name: str, *, raw_root: Path | None = None, no_extract: bool = False) -> Path:
    config = DATASETS[name]
    root = raw_root / name if raw_root else REPO_ROOT / config["root"]
    free_bytes = shutil.disk_usage(root.anchor if root.is_absolute() else REPO_ROOT).free
    required_bytes = config["peak_space_bytes"]
    print(
        f"Space estimate for {name}: download + extracted data approximately "
        f"{required_bytes / (1024**3):.1f} GiB peak; available {free_bytes / (1024**3):.1f} GiB.",
        flush=True,
    )
    if free_bytes < required_bytes:
        raise AcquisitionError(
            f"Insufficient free space for {name}: need about {required_bytes} bytes, have {free_bytes}."
        )
    root.mkdir(parents=True, exist_ok=True)
    archive_dir = REPO_ROOT / "data" / "raw" / ".downloads" / name
    if raw_root:
        archive_dir = root.parent / ".downloads" / name
    archive_dir.mkdir(parents=True, exist_ok=True)
    prior_manifest_path = _record_path(name)
    prior_hashes: dict[str, str] = {}
    if prior_manifest_path.is_file():
        try:
            prior_manifest = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
            prior_hashes = {
                Path(item["path"]).name: item["sha256"]
                for item in prior_manifest.get("archives", [])
                if isinstance(item, dict) and isinstance(item.get("path"), str) and isinstance(item.get("sha256"), str)
            }
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError) as exc:
            raise AcquisitionError(f"Cannot read prior acquisition manifest '{prior_manifest_path}': {exc}") from exc
    archive_records = []
    source_revision = config.get("source_revision")
    for entry in config["files"]:
        archive = root / entry["name"] if entry.get("archive") is None else archive_dir / entry["name"]
        # Earlier development runs placed AG News files in the archive cache.
        old_download = archive_dir / entry["name"]
        if entry.get("archive") is None and old_download.is_file() and not archive.exists():
            shutil.move(str(old_download), archive)
        if not archive.is_file():
            _download(entry["url"], archive, entry.get("size"))
        elif entry.get("size") is not None and archive.stat().st_size != entry["size"]:
            raise AcquisitionError(f"Existing archive has an unexpected size: {archive}")
        if entry.get("md5") and _md5(archive) != entry["md5"]:
            raise AcquisitionError(f"Official MD5 mismatch for {archive}")
        checksum = _sha256(archive)
        if entry["name"] in prior_hashes and checksum != prior_hashes[entry["name"]]:
            raise AcquisitionError(f"Existing archive SHA-256 differs from prior acquisition manifest: {archive}")
        archive_records.append({"url": entry["url"], "path": str(archive), "size_bytes": archive.stat().st_size, "sha256": checksum, "md5": entry.get("md5")})
        already_extracted = all((root / filename).exists() for filename in config["expected"])
        if not no_extract and not already_extracted:
            _extract(archive, root, entry.get("archive"))

    # Official CIFAR and Speech archives include one top-level directory.
    if name == "cifar10" and (root / "cifar-10-batches-py").is_dir():
        extracted = root / "cifar-10-batches-py"
        for child in extracted.iterdir():
            target = root / child.name
            if target.exists():
                raise AcquisitionError(f"Refusing to overwrite extracted path: {target}")
            shutil.move(str(child), target)
        extracted.rmdir()
    if name == "ucf101":
        split_dir = root / "ucfTrainTestlist"
        if split_dir.is_dir():
            for child in split_dir.iterdir():
                target = root / child.name
                if not target.exists():
                    shutil.copy2(child, target)
        video_dir = root / "UCF-101"
        if video_dir.is_dir():
            for class_dir in video_dir.iterdir():
                target = root / class_dir.name
                if target.exists():
                    raise AcquisitionError(f"Refusing to overwrite UCF101 class directory: {target}")
                shutil.move(str(class_dir), target)
            video_dir.rmdir()

    missing = [filename for filename in config["expected"] if not (root / filename).exists()]
    if not no_extract and missing:
        raise AcquisitionError(f"Extracted {name} layout is missing required paths: {missing}")
    record = {
        "dataset": name,
        "dataset_version": config["version"],
        "source_revision": source_revision,
        "source_url": [entry["url"] for entry in config["files"]],
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(root),
        "archives": archive_records,
        "expected_paths": config["expected"],
        "layout_validated": not no_extract,
        "redistribution": "not permitted by this project; source terms must be checked separately",
    }
    manifest = prior_manifest_path
    manifest.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=[*DATASETS, "all"])
    parser.add_argument("--raw-root", type=Path, help="alternate parent directory; creates one dataset subdirectory")
    parser.add_argument("--no-extract", action="store_true", help="download and hash only; do not extract")
    args = parser.parse_args(argv)
    names = list(DATASETS) if args.dataset == "all" else [args.dataset]
    total = sum(DATASETS[name]["peak_space_bytes"] for name in names)
    free_bytes = shutil.disk_usage(args.raw_root.anchor if args.raw_root and args.raw_root.is_absolute() else REPO_ROOT).free
    print(
        f"Planned peak space for {', '.join(names)}: about {total / (1024**3):.1f} GiB; "
        f"available {free_bytes / (1024**3):.1f} GiB.",
        flush=True,
    )
    if free_bytes < total:
        raise AcquisitionError(f"Insufficient free space: estimate {total} bytes, available {free_bytes}.")
    for name in names:
        print(f"Acquiring {name} ...", flush=True)
        try:
            print(acquire(name, raw_root=args.raw_root, no_extract=args.no_extract), flush=True)
        except (AcquisitionError, OSError, subprocess.CalledProcessError) as exc:
            parser.exit(2, f"acquisition failed for {name}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
