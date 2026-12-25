"""Tests for the benchmark runner. Session creation and inference
calls are always faked -- no test here touches onnxruntime or a real
model file, matching the pattern used for devices.py/models.py."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from npu_bench.devices import Device
from npu_bench.runner import (
    BenchmarkError,
    BenchmarkResult,
    _default_create_session,
    compare_devices,
    generate_dummy_inputs,
    measure_nvidia_gpu_power_w,
    measure_process_memory_mb,
    run_benchmark,
    sweep_batch_sizes,
)


@dataclass
class _FakeNode:
    name: str
    shape: list
    type: str


class _FakeSession:
    def __init__(self, inputs: list[_FakeNode]) -> None:
        self._inputs = inputs
        self.run_calls: list[dict] = []

    def get_inputs(self) -> list[_FakeNode]:
        return self._inputs

    def run(self, output_names, input_feed):
        self.run_calls.append(input_feed)
        return [np.zeros(1)]


class TestGenerateDummyInputs:
    def test_uses_declared_shape_and_dtype(self) -> None:
        session = _FakeSession([_FakeNode("pixel_values", [1, 3, 224, 224], "tensor(float)")])
        feed = generate_dummy_inputs(session)
        assert feed["pixel_values"].shape == (1, 3, 224, 224)
        assert feed["pixel_values"].dtype == np.float32

    def test_replaces_symbolic_dimension_names_with_a_concrete_size(self) -> None:
        session = _FakeSession(
            [_FakeNode("input_ids", ["batch_size", "sequence_length"], "tensor(int64)")]
        )
        feed = generate_dummy_inputs(session)
        assert feed["input_ids"].shape == (1, 1)

    def test_replaces_none_dimensions_with_a_concrete_size(self) -> None:
        session = _FakeSession([_FakeNode("x", [None, 10], "tensor(float)")])
        feed = generate_dummy_inputs(session)
        assert feed["x"].shape == (1, 10)

    def test_generates_a_feed_entry_per_input(self) -> None:
        session = _FakeSession(
            [
                _FakeNode("input_ids", [1, 8], "tensor(int64)"),
                _FakeNode("attention_mask", [1, 8], "tensor(int64)"),
                _FakeNode("token_type_ids", [1, 8], "tensor(int64)"),
            ]
        )
        feed = generate_dummy_inputs(session)
        assert set(feed) == {"input_ids", "attention_mask", "token_type_ids"}

    def test_bool_dtype_produces_only_0_and_1(self) -> None:
        session = _FakeSession([_FakeNode("mask", [100], "tensor(bool)")])
        feed = generate_dummy_inputs(session)
        assert feed["mask"].dtype == np.bool_
        assert set(np.unique(feed["mask"])).issubset({True, False})

    def test_unrecognized_onnx_type_falls_back_to_float32(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(complex64)")])
        feed = generate_dummy_inputs(session)
        assert feed["x"].dtype == np.float32

    def test_batch_size_overrides_a_dynamic_axis_0(self) -> None:
        session = _FakeSession(
            [_FakeNode("pixel_values", ["batch_size", 3, 224, 224], "tensor(float)")]
        )
        feed = generate_dummy_inputs(session, batch_size=8)
        assert feed["pixel_values"].shape == (8, 3, 224, 224)

    def test_batch_size_leaves_a_fixed_axis_0_alone(self) -> None:
        # A model whose exported batch dimension is a literal int, not
        # a symbolic name, wasn't built to accept a different one --
        # forcing batch_size here would hand it a shape it never
        # declared support for.
        session = _FakeSession([_FakeNode("x", [1, 10], "tensor(float)")])
        feed = generate_dummy_inputs(session, batch_size=8)
        assert feed["x"].shape == (1, 10)

    def test_batch_size_overrides_every_input_with_a_dynamic_axis_0(self) -> None:
        session = _FakeSession(
            [
                _FakeNode("input_ids", ["batch_size", 8], "tensor(int64)"),
                _FakeNode("attention_mask", ["batch_size", 8], "tensor(int64)"),
            ]
        )
        feed = generate_dummy_inputs(session, batch_size=4)
        assert feed["input_ids"].shape == (4, 8)
        assert feed["attention_mask"].shape == (4, 8)

    def test_default_batch_size_is_one(self) -> None:
        session = _FakeSession([_FakeNode("x", ["batch_size", 10], "tensor(float)")])
        feed = generate_dummy_inputs(session)
        assert feed["x"].shape == (1, 10)


class TestMeasureProcessMemoryMb:
    def test_returns_a_positive_number_for_the_real_running_process(self) -> None:
        # psutil is a real base dependency -- this exercises the
        # actual import path, not a fake.
        memory = measure_process_memory_mb()
        assert memory is not None
        assert memory > 0

    def test_returns_none_when_psutil_is_not_installed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys

        monkeypatch.setitem(sys.modules, "psutil", None)
        assert measure_process_memory_mb() is None


class TestMeasureNvidiaGpuPowerW:
    def test_parses_a_well_formed_nvidia_smi_response(self) -> None:
        power = measure_nvidia_gpu_power_w(run=lambda args: "45.23\n")
        assert power == pytest.approx(45.23)

    def test_returns_none_when_nvidia_smi_is_not_found(self) -> None:
        def missing(args: list[str]) -> str:
            raise FileNotFoundError("nvidia-smi not on PATH")

        assert measure_nvidia_gpu_power_w(run=missing) is None

    def test_returns_none_on_timeout(self) -> None:
        import subprocess

        def timing_out(args: list[str]) -> str:
            raise subprocess.TimeoutExpired(args, 5)

        assert measure_nvidia_gpu_power_w(run=timing_out) is None

    def test_returns_none_for_empty_output(self) -> None:
        assert measure_nvidia_gpu_power_w(run=lambda args: "") is None

    def test_returns_none_for_unparseable_output(self) -> None:
        assert measure_nvidia_gpu_power_w(run=lambda args: "N/A\n") is None

    def test_uses_only_the_first_line_when_multiple_gpus_are_reported(self) -> None:
        power = measure_nvidia_gpu_power_w(run=lambda args: "88.00\n45.23\n")
        assert power == pytest.approx(88.00)


class TestBenchmarkResult:
    def test_mean_ms(self) -> None:
        result = BenchmarkResult("m", "cpu", "CPUExecutionProvider", 0, (10.0, 20.0, 30.0))
        assert result.mean_ms == 20.0

    def test_min_and_max_ms(self) -> None:
        result = BenchmarkResult("m", "cpu", "CPUExecutionProvider", 0, (5.0, 1.0, 9.0))
        assert result.min_ms == 1.0
        assert result.max_ms == 9.0

    def test_timed_runs_counts_latencies(self) -> None:
        result = BenchmarkResult("m", "cpu", "CPUExecutionProvider", 0, (1.0, 2.0, 3.0, 4.0))
        assert result.timed_runs == 4

    def test_p50_of_an_odd_count_is_the_middle_value(self) -> None:
        result = BenchmarkResult("m", "cpu", "CPUExecutionProvider", 0, (1.0, 2.0, 3.0))
        assert result.p50_ms == 2.0

    def test_p50_of_uniform_latencies_equals_that_latency(self) -> None:
        result = BenchmarkResult("m", "cpu", "CPUExecutionProvider", 0, (7.0,) * 10)
        assert result.p50_ms == 7.0
        assert result.p95_ms == 7.0
        assert result.p99_ms == 7.0

    def test_percentiles_are_nondecreasing(self) -> None:
        result = BenchmarkResult(
            "m", "cpu", "CPUExecutionProvider", 0, tuple(float(i) for i in range(1, 101))
        )
        assert result.p50_ms <= result.p95_ms <= result.p99_ms <= result.max_ms

    def test_throughput_is_the_inverse_of_mean_latency(self) -> None:
        result = BenchmarkResult("m", "cpu", "CPUExecutionProvider", 0, (100.0, 100.0))
        assert result.throughput_ips == pytest.approx(10.0)

    def test_default_batch_size_is_one(self) -> None:
        result = BenchmarkResult("m", "cpu", "CPUExecutionProvider", 0, (100.0,))
        assert result.batch_size == 1

    def test_throughput_scales_with_batch_size(self) -> None:
        result = BenchmarkResult(
            "m", "cpu", "CPUExecutionProvider", 0, (100.0, 100.0), batch_size=8
        )
        # 8 inferences complete every 100ms -> 80/sec, not 10/sec.
        assert result.throughput_ips == pytest.approx(80.0)

    def test_empty_latencies_do_not_crash(self) -> None:
        result = BenchmarkResult("m", "cpu", "CPUExecutionProvider", 0, ())
        assert result.mean_ms == 0.0
        assert result.p50_ms == 0.0
        assert result.throughput_ips == 0.0


class TestDefaultCreateSession:
    """Guards a real bug found by running against actual hardware:
    ONNX Runtime doesn't raise when a requested execution provider
    can't be used (e.g. DirectML's device_filter="npu" against the
    standard onnxruntime-directml PyPI build, which isn't compiled
    with NPU adapter enumeration) -- it logs a warning and silently
    falls back, so a naive caller would report a CPU run as an NPU
    one. See runner.py and the README's DirectML section."""

    class _FakeOrtSession:
        def __init__(self, *args, active_providers=(), **kwargs) -> None:
            self._active_providers = active_providers

        def get_providers(self):
            return list(self._active_providers)

    def test_raises_when_ort_silently_falls_back_to_a_different_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import onnxruntime as ort

        monkeypatch.setattr(
            ort,
            "InferenceSession",
            lambda *a, **k: self._FakeOrtSession(active_providers=["CPUExecutionProvider"]),
        )

        with pytest.raises(BenchmarkError, match="silently fell back"):
            _default_create_session("model.onnx", "DmlExecutionProvider", "npu")

    def test_returns_the_session_when_the_requested_provider_is_actually_active(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import onnxruntime as ort

        fake = self._FakeOrtSession(
            active_providers=["DmlExecutionProvider", "CPUExecutionProvider"]
        )
        monkeypatch.setattr(ort, "InferenceSession", lambda *a, **k: fake)

        result = _default_create_session("model.onnx", "DmlExecutionProvider", "gpu")

        assert result is fake

    def test_cpu_provider_needs_no_active_provider_check_to_pass(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import onnxruntime as ort

        fake = self._FakeOrtSession(active_providers=["CPUExecutionProvider"])
        monkeypatch.setattr(ort, "InferenceSession", lambda *a, **k: fake)

        result = _default_create_session("model.onnx", "CPUExecutionProvider", "cpu")

        assert result is fake


class TestRunBenchmark:
    def _npu_device(self, providers=("DmlExecutionProvider",)) -> Device:
        return Device(name="Test NPU", device_type="npu", providers=providers)

    def _fake_create_session(self, session: _FakeSession):
        calls = []

        def create(model_path: str, provider: str, device_type: str):
            calls.append((model_path, provider, device_type))
            return session

        return create, calls

    def test_raises_when_no_matching_device_is_detected(self) -> None:
        with pytest.raises(BenchmarkError, match="No npu device"):
            run_benchmark("model.onnx", "npu", devices=[Device(name="CPU", device_type="cpu")])

    def test_raises_when_the_device_has_no_matching_provider(self) -> None:
        with pytest.raises(BenchmarkError, match="no matching"):
            run_benchmark(
                "model.onnx",
                "npu",
                devices=[Device(name="Test NPU", device_type="npu", providers=())],
            )

    def test_uses_the_only_available_provider(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])
        create, calls = self._fake_create_session(session)

        run_benchmark(
            "model.onnx",
            "npu",
            warmup=0,
            iterations=1,
            devices=[self._npu_device(providers=("DmlExecutionProvider",))],
            create_session=create,
        )

        assert calls[0] == ("model.onnx", "DmlExecutionProvider", "npu")

    def test_prefers_a_vendor_npu_provider_over_directml(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])
        create, calls = self._fake_create_session(session)

        run_benchmark(
            "model.onnx",
            "npu",
            warmup=0,
            iterations=1,
            # Listed DirectML-first deliberately -- priority ordering,
            # not tuple order, should decide which gets tried first.
            devices=[
                self._npu_device(providers=("DmlExecutionProvider", "VitisAIExecutionProvider"))
            ],
            create_session=create,
        )

        assert calls[0] == ("model.onnx", "VitisAIExecutionProvider", "npu")

    def test_falls_through_to_the_next_candidate_when_the_first_fails_to_activate(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])
        calls = []

        def create(model_path: str, provider: str, device_type: str):
            calls.append((model_path, provider, device_type))
            if provider == "VitisAIExecutionProvider":
                raise BenchmarkError("VitisAIExecutionProvider: not actually installed")
            return session

        result = run_benchmark(
            "model.onnx",
            "npu",
            warmup=0,
            iterations=1,
            devices=[
                self._npu_device(providers=("VitisAIExecutionProvider", "DmlExecutionProvider"))
            ],
            create_session=create,
        )

        assert [c[1] for c in calls] == ["VitisAIExecutionProvider", "DmlExecutionProvider"]
        assert result.provider == "DmlExecutionProvider"

    def test_raises_with_every_attempted_provider_listed_when_all_candidates_fail(self) -> None:
        def always_fails(model_path: str, provider: str, device_type: str):
            raise BenchmarkError(f"{provider}: no device found")

        with pytest.raises(BenchmarkError) as excinfo:
            run_benchmark(
                "model.onnx",
                "npu",
                devices=[
                    self._npu_device(providers=("VitisAIExecutionProvider", "DmlExecutionProvider"))
                ],
                create_session=always_fails,
            )

        message = str(excinfo.value)
        assert "VitisAIExecutionProvider" in message
        assert "DmlExecutionProvider" in message

    def test_warmup_runs_are_not_included_in_latencies(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])
        create, _ = self._fake_create_session(session)

        result = run_benchmark(
            "model.onnx",
            "npu",
            warmup=3,
            iterations=5,
            devices=[self._npu_device()],
            create_session=create,
        )

        assert len(session.run_calls) == 8  # 3 warmup + 5 timed
        assert result.timed_runs == 5

    def test_result_carries_model_device_and_provider(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])
        create, _ = self._fake_create_session(session)

        result = run_benchmark(
            "my-model.onnx",
            "npu",
            warmup=0,
            iterations=1,
            devices=[self._npu_device()],
            create_session=create,
        )

        assert result.model == "my-model.onnx"
        assert result.device == "npu"
        assert result.provider == "DmlExecutionProvider"

    def test_uses_the_injected_input_generator(self) -> None:
        session = _FakeSession([])
        create, _ = self._fake_create_session(session)
        sentinel = {"custom": np.zeros(1)}

        run_benchmark(
            "model.onnx",
            "npu",
            warmup=0,
            iterations=1,
            devices=[self._npu_device()],
            create_session=create,
            generate_inputs=lambda s: sentinel,
        )

        assert session.run_calls == [sentinel]

    def test_defaults_to_real_detect_devices_when_none_given(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "npu_bench.devices.detect_devices",
            lambda: [
                Device(name="Test CPU", device_type="cpu", providers=("CPUExecutionProvider",))
            ],
        )
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])
        create, calls = self._fake_create_session(session)

        run_benchmark("model.onnx", "cpu", warmup=0, iterations=1, create_session=create)

        assert calls[0] == ("model.onnx", "CPUExecutionProvider", "cpu")

    def test_records_peak_memory_from_the_injected_measurer(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])
        create, _ = self._fake_create_session(session)

        result = run_benchmark(
            "model.onnx",
            "cpu",
            warmup=0,
            iterations=1,
            devices=[Device(name="CPU", device_type="cpu", providers=("CPUExecutionProvider",))],
            create_session=create,
            measure_memory=lambda: 123.4,
        )

        assert result.peak_memory_mb == 123.4

    def test_records_power_draw_for_a_gpu_benchmark(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])
        create, _ = self._fake_create_session(session)

        result = run_benchmark(
            "model.onnx",
            "gpu",
            warmup=0,
            iterations=1,
            devices=[Device(name="GPU", device_type="gpu", providers=("DmlExecutionProvider",))],
            create_session=create,
            measure_power=lambda: 42.0,
        )

        assert result.power_draw_w == 42.0

    def test_does_not_measure_power_for_a_cpu_benchmark(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])
        create, _ = self._fake_create_session(session)
        power_calls = []

        result = run_benchmark(
            "model.onnx",
            "cpu",
            warmup=0,
            iterations=1,
            devices=[Device(name="CPU", device_type="cpu", providers=("CPUExecutionProvider",))],
            create_session=create,
            measure_power=lambda: power_calls.append(1) or 42.0,
        )

        assert power_calls == []
        assert result.power_draw_w is None

    def test_default_batch_size_is_one(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])
        create, _ = self._fake_create_session(session)

        result = run_benchmark(
            "model.onnx",
            "cpu",
            warmup=0,
            iterations=1,
            devices=[Device(name="CPU", device_type="cpu", providers=("CPUExecutionProvider",))],
            create_session=create,
        )

        assert result.batch_size == 1

    def test_batch_size_is_recorded_on_the_result_and_reaches_generate_dummy_inputs(self) -> None:
        session = _FakeSession([_FakeNode("x", ["batch_size", 10], "tensor(float)")])
        create, _ = self._fake_create_session(session)

        result = run_benchmark(
            "model.onnx",
            "cpu",
            warmup=0,
            iterations=1,
            batch_size=8,
            devices=[Device(name="CPU", device_type="cpu", providers=("CPUExecutionProvider",))],
            create_session=create,
        )

        assert result.batch_size == 8
        assert session.run_calls[0]["x"].shape == (8, 10)

    def test_an_injected_generate_inputs_still_works_without_a_batch_size_argument(self) -> None:
        # The 1-argument generate_inputs contract predates batch_size
        # and must keep working unchanged for existing callers that
        # override it.
        session = _FakeSession([])
        create, _ = self._fake_create_session(session)
        sentinel = {"custom": np.zeros(1)}

        run_benchmark(
            "model.onnx",
            "cpu",
            warmup=0,
            iterations=1,
            batch_size=8,
            devices=[Device(name="CPU", device_type="cpu", providers=("CPUExecutionProvider",))],
            create_session=create,
            generate_inputs=lambda s: sentinel,
        )

        assert session.run_calls == [sentinel]


class TestCompareDevices:
    def _devices(self) -> list[Device]:
        return [
            Device(name="Test NPU", device_type="npu", providers=("DmlExecutionProvider",)),
            Device(name="Test GPU", device_type="gpu", providers=("DmlExecutionProvider",)),
            Device(name="Test CPU", device_type="cpu", providers=("CPUExecutionProvider",)),
        ]

    def test_returns_one_entry_per_requested_device_type(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])

        def create(model_path: str, provider: str, device_type: str):
            return session

        results = compare_devices(
            "model.onnx",
            ("npu", "gpu", "cpu"),
            warmup=0,
            iterations=1,
            devices=self._devices(),
            create_session=create,
        )

        assert set(results) == {"npu", "gpu", "cpu"}

    def test_a_failing_device_does_not_stop_the_others_from_being_benchmarked(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])

        def create(model_path: str, provider: str, device_type: str):
            if device_type == "npu":
                raise BenchmarkError("NPU provider didn't activate")
            return session

        results = compare_devices(
            "model.onnx",
            ("npu", "gpu", "cpu"),
            warmup=0,
            iterations=1,
            devices=self._devices(),
            create_session=create,
        )

        assert isinstance(results["npu"], BenchmarkError)
        assert isinstance(results["gpu"], BenchmarkResult)
        assert isinstance(results["cpu"], BenchmarkResult)

    def test_detects_devices_only_once_for_every_device_type(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        detect_calls = []

        def fake_detect_devices():
            detect_calls.append(1)
            return self._devices()

        monkeypatch.setattr("npu_bench.devices.detect_devices", fake_detect_devices)
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])

        def create(model_path: str, provider: str, device_type: str):
            return session

        compare_devices(
            "model.onnx", ("npu", "gpu", "cpu"), warmup=0, iterations=1, create_session=create
        )

        assert len(detect_calls) == 1

    def test_each_result_carries_its_own_device_type(self) -> None:
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])

        def create(model_path: str, provider: str, device_type: str):
            return session

        results = compare_devices(
            "model.onnx",
            ("gpu", "cpu"),
            warmup=0,
            iterations=1,
            devices=self._devices(),
            create_session=create,
        )

        assert results["gpu"].device == "gpu"
        assert results["cpu"].device == "cpu"


class TestSweepBatchSizes:
    def _device(self) -> Device:
        return Device(name="Test CPU", device_type="cpu", providers=("CPUExecutionProvider",))

    def test_returns_one_result_per_batch_size(self) -> None:
        session = _FakeSession([_FakeNode("x", ["batch_size", 10], "tensor(float)")])

        def create(model_path: str, provider: str, device_type: str):
            return session

        results = sweep_batch_sizes(
            "model.onnx",
            "cpu",
            (1, 2, 4),
            warmup=0,
            iterations=1,
            devices=[self._device()],
            create_session=create,
        )

        assert [r.batch_size for r in results] == [1, 2, 4]

    def test_each_result_reflects_its_own_batch_sizes_input_shape(self) -> None:
        session = _FakeSession([_FakeNode("x", ["batch_size", 10], "tensor(float)")])
        shapes_seen = []

        def create(model_path: str, provider: str, device_type: str):
            return session

        orig_run = session.run

        def recording_run(output_names, input_feed):
            shapes_seen.append(input_feed["x"].shape)
            return orig_run(output_names, input_feed)

        session.run = recording_run

        sweep_batch_sizes(
            "model.onnx",
            "cpu",
            (1, 2, 4),
            warmup=0,
            iterations=1,
            devices=[self._device()],
            create_session=create,
        )

        # One shape per batch size (warmup=0, iterations=1 -- a single
        # run() call per sweep entry).
        assert shapes_seen == [(1, 10), (2, 10), (4, 10)]

    def test_a_failing_batch_size_raises_and_aborts_the_sweep(self) -> None:
        # Confirms sweep_batch_sizes doesn't catch/skip a failure the
        # way compare_devices does for a bad device -- see the
        # function's doc comment on why the two shouldn't behave the
        # same way.
        def always_fails(model_path: str, provider: str, device_type: str):
            raise BenchmarkError(f"{provider}: no device found")

        with pytest.raises(BenchmarkError):
            sweep_batch_sizes(
                "model.onnx",
                "cpu",
                (1, 2, 4),
                devices=[self._device()],
                create_session=always_fails,
            )

    def test_detects_devices_only_once_for_the_whole_sweep(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        detect_calls = []

        def fake_detect_devices():
            detect_calls.append(1)
            return [self._device()]

        monkeypatch.setattr("npu_bench.devices.detect_devices", fake_detect_devices)
        session = _FakeSession([_FakeNode("x", [1], "tensor(float)")])

        def create(model_path: str, provider: str, device_type: str):
            return session

        sweep_batch_sizes(
            "model.onnx", "cpu", (1, 2, 4), warmup=0, iterations=1, create_session=create
        )

        assert len(detect_calls) == 1

    def test_default_batch_sizes_cover_1_through_32(self) -> None:
        session = _FakeSession([_FakeNode("x", ["batch_size", 10], "tensor(float)")])

        def create(model_path: str, provider: str, device_type: str):
            return session

        results = sweep_batch_sizes(
            "model.onnx",
            "cpu",
            warmup=0,
            iterations=1,
            devices=[self._device()],
            create_session=create,
        )

        assert [r.batch_size for r in results] == [1, 2, 4, 8, 16, 32]
