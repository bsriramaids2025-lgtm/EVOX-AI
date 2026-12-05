from __future__ import annotations

import io
import importlib.util
import tarfile
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "acquire_datasets.py"
_SPEC = importlib.util.spec_from_file_location("evox_acquire_datasets", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
acquire_datasets = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(acquire_datasets)


class _Response:
    def __init__(self, status_code: int, payload: bytes) -> None:
        self.status_code = status_code
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError("HTTP failure")

    def iter_content(self, _size: int):
        yield self.payload

    def close(self) -> None:
        pass


def test_download_resumes_partial_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = []

    def fake_get(_url, *, headers, **_kwargs):
        calls.append(headers)
        return _Response(206, b"def")

    monkeypatch.setattr(acquire_datasets.requests, "get", fake_get)
    target = tmp_path / "data.bin"
    target.with_name("data.bin.part").write_bytes(b"abc")

    acquire_datasets._download("https://example.test/data.bin", target, expected_size=6)

    assert calls == [{"Range": "bytes=3-"}]
    assert target.read_bytes() == b"abcdef"


def test_download_restarts_when_server_ignores_range(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []

    def fake_get(_url, *, headers=None, **_kwargs):
        calls.append(headers or {})
        if headers:
            return _Response(200, b"abcdef")
        return _Response(200, b"abcdef")

    monkeypatch.setattr(acquire_datasets.requests, "get", fake_get)
    target = tmp_path / "data.bin"
    target.with_name("data.bin.part").write_bytes(b"abc")

    acquire_datasets._download("https://example.test/data.bin", target, expected_size=6)

    assert calls == [{"Range": "bytes=3-"}, {}]
    assert target.read_bytes() == b"abcdef"


def test_tar_extraction_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        payload = b"unsafe"
        member = tarfile.TarInfo("../outside.txt")
        member.size = len(payload)
        stream.addfile(member, io.BytesIO(payload))

    with pytest.raises(acquire_datasets.AcquisitionError, match="Unsafe archive member"):
        acquire_datasets._extract(archive, tmp_path / "destination", "tar.gz")


def test_safe_target_rejects_absolute_and_parent_paths(tmp_path: Path) -> None:
    with pytest.raises(acquire_datasets.AcquisitionError):
        acquire_datasets._safe_target(tmp_path, "../escape")
    with pytest.raises(acquire_datasets.AcquisitionError):
        acquire_datasets._safe_target(tmp_path, "C:/escape")
