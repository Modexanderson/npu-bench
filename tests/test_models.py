"""Tests for the model zoo. Downloads are always faked via the
injectable `download` callable -- no test here touches the network.

`fixtures/bert-tiny.onnx` is a real copy of the actual bert-tiny zoo
entry (the smallest one, at ~450KB), used so the happy-path tests
exercise real checksum verification against real bytes rather than
synthetic data that can only ever fail the check.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from npu_bench.models import (
    MODEL_ZOO,
    ChecksumMismatchError,
    ModelDownloadError,
    UnknownModelError,
    get_model,
    list_models,
)

_SPEC = MODEL_ZOO["bert-tiny"]
_FIXTURE = Path(__file__).parent / "fixtures" / "bert-tiny.onnx"


def _write_n_bytes(dest: Path, n: int) -> None:
    dest.write_bytes(b"\x00" * n)


def _real_download(url: str, dest: Path) -> None:
    """A fake `download` that copies the real fixture -- its size and
    checksum genuinely match _SPEC, unlike synthetic zero-filled data."""
    dest.write_bytes(_FIXTURE.read_bytes())


class TestListModels:
    def test_returns_all_registered_models(self) -> None:
        names = {spec.name for spec in list_models()}
        assert names == {
            "mobilenetv2",
            "mobilenetv2-int8",
            "resnet50",
            "resnet50-int8",
            "bert-tiny",
            "whisper-tiny",
        }

    def test_every_entry_has_a_nonempty_description(self) -> None:
        for spec in list_models():
            assert spec.description


class TestGetModel:
    def test_unknown_model_raises_with_available_names_listed(self, tmp_path: Path) -> None:
        with pytest.raises(UnknownModelError, match="mobilenetv2"):
            get_model("not-a-real-model", cache_dir=tmp_path)

    def test_returns_the_cached_path_without_downloading_when_already_present(
        self, tmp_path: Path
    ) -> None:
        dest = tmp_path / _SPEC.filename
        _write_n_bytes(dest, _SPEC.size_bytes)
        calls = []

        result = get_model(
            "bert-tiny", cache_dir=tmp_path, download=lambda url, d: calls.append((url, d))
        )

        assert result == dest
        assert calls == []

    def test_a_cached_file_with_the_wrong_size_triggers_a_redownload(self, tmp_path: Path) -> None:
        dest = tmp_path / _SPEC.filename
        _write_n_bytes(dest, 10)  # wrong size -- looks like a stale/partial file
        calls = []

        def counting_download(url: str, d: Path) -> None:
            calls.append(url)
            _real_download(url, d)

        result = get_model("bert-tiny", cache_dir=tmp_path, download=counting_download)

        assert calls == [_SPEC.url]
        assert result == dest

    def test_downloads_verifies_and_caches_on_first_call(self, tmp_path: Path) -> None:
        result = get_model("bert-tiny", cache_dir=tmp_path, download=_real_download)

        assert result == tmp_path / _SPEC.filename
        assert result.read_bytes() == _FIXTURE.read_bytes()
        assert not (tmp_path / (_SPEC.filename + ".part")).exists()

    def test_second_call_reuses_the_cache_without_redownloading(self, tmp_path: Path) -> None:
        get_model("bert-tiny", cache_dir=tmp_path, download=_real_download)
        calls = []

        get_model("bert-tiny", cache_dir=tmp_path, download=lambda url, d: calls.append(url))

        assert calls == []

    def test_wrong_size_raises_and_cleans_up_the_partial_file(self, tmp_path: Path) -> None:
        def fake_download(url: str, dest: Path) -> None:
            _write_n_bytes(dest, _SPEC.size_bytes - 1)  # one byte short

        with pytest.raises(ModelDownloadError):
            get_model("bert-tiny", cache_dir=tmp_path, download=fake_download)

        assert not (tmp_path / (_SPEC.filename + ".part")).exists()
        assert not (tmp_path / _SPEC.filename).exists()

    def test_right_size_wrong_checksum_raises_and_cleans_up(self, tmp_path: Path) -> None:
        def fake_download(url: str, dest: Path) -> None:
            _write_n_bytes(dest, _SPEC.size_bytes)  # right size, wrong (zeroed) content

        with pytest.raises(ChecksumMismatchError):
            get_model("bert-tiny", cache_dir=tmp_path, download=fake_download)

        assert not (tmp_path / (_SPEC.filename + ".part")).exists()
        assert not (tmp_path / _SPEC.filename).exists()

    def test_creates_the_cache_dir_if_missing(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "nested" / "cache"

        get_model("bert-tiny", cache_dir=cache_dir, download=_real_download)

        assert cache_dir.is_dir()
