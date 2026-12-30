"""Tests for precision comparison. FP16 conversion against a real
model and real onnx/onnxconverter-common is exercised directly where
it's cheap and deterministic to do so (mobilenetv2, verified to
convert cleanly -- see quantization.py's module docstring); the
*failure* path (a model that doesn't survive conversion) is tested via
a fake rather than needing a second real model fixture to prove it."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from npu_bench.devices import Device
from npu_bench.models import MODEL_ZOO, UnknownModelError, get_model
from npu_bench.quantization import QuantizationError, compare_precisions, convert_to_fp16
from npu_bench.runner import BenchmarkError, BenchmarkResult


def _seed_cached_mobilenetv2(cache_dir: Path) -> None:
    """Copies the already-downloaded real mobilenetv2 model into an
    otherwise-empty cache_dir, so tests that need a real fp32 file on
    disk (to exercise a monkeypatched conversion step, not the
    download itself) don't re-fetch it from the network every run."""
    real_path = get_model("mobilenetv2")
    shutil.copy(real_path, cache_dir / MODEL_ZOO["mobilenetv2"].filename)


class _FakeNode:
    def __init__(self, name: str, shape: list, dtype: str) -> None:
        self.name = name
        self.shape = shape
        self.type = dtype


class _FakeSession:
    def __init__(self) -> None:
        self._inputs = [_FakeNode("x", [1], "tensor(float)")]

    def get_inputs(self):
        return self._inputs

    def run(self, output_names, input_feed):
        import numpy as np

        return [np.zeros(1)]


def _cpu_device() -> Device:
    return Device(name="Test CPU", device_type="cpu", providers=("CPUExecutionProvider",))


def _fake_create_session(model_path: str, provider: str, device_type: str) -> _FakeSession:
    return _FakeSession()


class TestConvertToFp16:
    def test_converts_a_real_model_that_is_known_to_survive_conversion(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("onnx")
        pytest.importorskip("onnxconverter_common")
        from npu_bench.models import get_model

        fp32_path = get_model("mobilenetv2")
        dest = tmp_path / "mobilenetv2-fp16.onnx"

        result = convert_to_fp16(fp32_path, dest)

        assert result == dest
        assert dest.exists()

    def test_raises_quantization_error_when_dependencies_are_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys

        monkeypatch.setitem(sys.modules, "onnx", None)
        with pytest.raises(QuantizationError, match="quantization.*extra"):
            convert_to_fp16("fp32.onnx", tmp_path / "out.onnx")

    def test_raises_quantization_error_and_cleans_up_when_the_result_does_not_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("onnx")
        pytest.importorskip("onnxconverter_common")
        from npu_bench.models import get_model

        fp32_path = get_model("mobilenetv2")
        dest = tmp_path / "out.onnx"

        def broken_session(*args, **kwargs):
            raise RuntimeError("Type Error: simulated load failure")

        monkeypatch.setattr("onnxruntime.InferenceSession", broken_session)

        with pytest.raises(QuantizationError, match="can't load"):
            convert_to_fp16(fp32_path, dest)
        assert not dest.exists()


class TestComparePrecisions:
    # These four exercise real fp32/int8 model-zoo lookups (and, since
    # nothing mocks it, a real FP16 conversion) -- deliberately NOT
    # given an isolated tmp_path cache_dir, so they reuse this
    # session's already-downloaded/converted real cache instead of
    # forcing a fresh multi-MB download on every test run.

    def test_returns_fp32_fp16_and_int8_entries(self) -> None:
        results = compare_precisions(
            "mobilenetv2",
            "cpu",
            warmup=0,
            iterations=1,
            devices=[_cpu_device()],
            create_session=_fake_create_session,
        )
        assert set(results) == {"fp32", "fp16", "int8"}

    def test_fp32_uses_the_zoo_model_directly(self) -> None:
        results = compare_precisions(
            "mobilenetv2",
            "cpu",
            warmup=0,
            iterations=1,
            devices=[_cpu_device()],
            create_session=_fake_create_session,
        )
        assert isinstance(results["fp32"], BenchmarkResult)

    def test_int8_reports_a_clean_error_when_no_variant_is_registered(self) -> None:
        results = compare_precisions(
            "bert-tiny",
            "cpu",
            warmup=0,
            iterations=1,
            devices=[_cpu_device()],
            create_session=_fake_create_session,
        )
        assert isinstance(results["int8"], BenchmarkError)
        assert "No INT8 variant" in str(results["int8"])

    def test_int8_succeeds_when_a_variant_is_registered(self) -> None:
        results = compare_precisions(
            "mobilenetv2",
            "cpu",
            warmup=0,
            iterations=1,
            devices=[_cpu_device()],
            create_session=_fake_create_session,
        )
        assert isinstance(results["int8"], BenchmarkResult)

    def test_fp16_conversion_failure_is_reported_as_a_clean_error_not_raised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "npu_bench.quantization.convert_to_fp16",
            lambda *a, **k: (_ for _ in ()).throw(QuantizationError("can't load")),
        )
        _seed_cached_mobilenetv2(tmp_path)

        results = compare_precisions(
            "mobilenetv2",
            "cpu",
            warmup=0,
            iterations=1,
            devices=[_cpu_device()],
            cache_dir=tmp_path,
            create_session=_fake_create_session,
        )

        assert isinstance(results["fp16"], QuantizationError)

    def test_unknown_model_name_raises_rather_than_being_reported_per_row(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(UnknownModelError):
            compare_precisions(
                "not-a-real-model",
                "cpu",
                devices=[_cpu_device()],
                cache_dir=tmp_path,
                create_session=_fake_create_session,
            )

    def test_reuses_a_cached_fp16_conversion_on_a_second_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = []

        def fake_convert(fp32, dest):
            calls.append(1)
            Path(dest).write_bytes(b"x")
            return dest

        monkeypatch.setattr("npu_bench.quantization.convert_to_fp16", fake_convert)
        _seed_cached_mobilenetv2(tmp_path)

        compare_precisions(
            "mobilenetv2",
            "cpu",
            warmup=0,
            iterations=1,
            devices=[_cpu_device()],
            cache_dir=tmp_path,
            create_session=_fake_create_session,
        )
        compare_precisions(
            "mobilenetv2",
            "cpu",
            warmup=0,
            iterations=1,
            devices=[_cpu_device()],
            cache_dir=tmp_path,
            create_session=_fake_create_session,
        )

        assert len(calls) == 1
