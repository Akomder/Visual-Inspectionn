"""Tests for archive verification.

Regression coverage for a failure that cost an hour of wall clock: a 1.93GB download with
a zero-gap at offset 6MB opened cleanly, listed 59 members, and extracted one object out of
twelve without raising anything. Two consecutive zero blocks are a valid tar
end-of-archive marker, so truncation is silent by construction -- which is exactly why it
needs an explicit check rather than trusting ``tarfile`` not to complain.
"""

from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from download_visa import EXPECTED_OBJECTS, verify


def _make_tar(path: Path, n_objects: int, files_per_object: int) -> None:
    with tarfile.open(path, "w") as tf:
        for obj in range(n_objects):
            for i in range(files_per_object):
                data = b"x" * 16
                info = tarfile.TarInfo(f"object{obj:02d}/Data/Images/Normal/{i:04d}.JPG")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))


def test_truncated_archive_is_rejected(tmp_path, monkeypatch) -> None:
    """The exact shape of the real failure: a valid, readable, tiny archive."""
    monkeypatch.setattr("download_visa._content_length", lambda: None)
    path = tmp_path / "truncated.tar"
    _make_tar(path, n_objects=1, files_per_object=50)

    # tarfile itself is perfectly happy with it -- that is the trap.
    with tarfile.open(path) as tf:
        assert len(tf.getnames()) == 50

    with pytest.raises(SystemExit, match="truncated"):
        verify(path)


def test_archive_with_too_few_objects_is_rejected(tmp_path, monkeypatch) -> None:
    """Enough members but only a few objects — a partial extract of the same kind."""
    monkeypatch.setattr("download_visa._content_length", lambda: None)
    path = tmp_path / "partial.tar"
    _make_tar(path, n_objects=3, files_per_object=4000)

    with pytest.raises(SystemExit, match="truncated"):
        verify(path)


def test_complete_archive_passes(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("download_visa._content_length", lambda: None)
    path = tmp_path / "complete.tar"
    _make_tar(path, n_objects=EXPECTED_OBJECTS, files_per_object=900)
    verify(path)  # must not raise


def test_size_mismatch_is_rejected_before_reading(tmp_path, monkeypatch) -> None:
    """A short file is caught by byte count even if it happens to parse."""
    path = tmp_path / "short.tar"
    _make_tar(path, n_objects=EXPECTED_OBJECTS, files_per_object=900)
    monkeypatch.setattr("download_visa._content_length", lambda: path.stat().st_size + 1024)

    with pytest.raises(SystemExit, match="incomplete"):
        verify(path)


def test_non_tar_is_rejected(tmp_path, monkeypatch) -> None:
    """An HTML error page saved under a .tar name must not reach the extract step."""
    monkeypatch.setattr("download_visa._content_length", lambda: None)
    path = tmp_path / "error.tar"
    path.write_bytes(b"<html><body>403 Forbidden</body></html>")

    with pytest.raises(SystemExit, match="not a readable tar"):
        verify(path)
