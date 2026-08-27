"""Tests for hardware detection.

GPU/NPU enumeration is Windows-only and shells out to PowerShell, so
these tests inject a fake `run_powershell` rather than requiring a
real Windows machine -- CI runs on ubuntu-latest. The PnP-class-to
device-type mapping (ComputeAccelerator/NeuralProcessors -> npu,
Display -> gpu) is exercised against fixture JSON shaped exactly like
`Get-PnpDevice | ConvertTo-Json` actually produces, verified against a
real Ryzen AI 9 HX 370 machine (see devices.py's module docstring).
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from npu_bench.devices import (
    Device,
    _cpu_device,
    _detect_windows_devices,
    _providers_for,
    _run_powershell,
    available_providers,
    detect_devices,
)


class TestCpuDevice:
    def test_always_returns_a_cpu_device(self) -> None:
        device = _cpu_device()
        assert device.device_type == "cpu"
        assert device.name


class TestRunPowershell:
    def test_returns_stdout_even_when_the_process_exits_nonzero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Verified on real hardware: Get-PnpDevice -Class A,B,C exits 1
        # whenever any single requested class doesn't exist on this
        # system (this dev machine has no NeuralProcessors-class
        # device), even though it still writes complete, valid JSON
        # for the classes that do exist. Discarding stdout just
        # because the process exited nonzero would throw away good
        # data -- see _run_powershell's doc comment.
        fake_result = subprocess.CompletedProcess(
            args=["powershell"], returncode=1, stdout='[{"FriendlyName":"Test"}]', stderr=""
        )
        monkeypatch.setattr("npu_bench.devices.subprocess.run", lambda *a, **k: fake_result)

        assert _run_powershell("Get-PnpDevice") == '[{"FriendlyName":"Test"}]'


class TestDetectWindowsDevices:
    def test_returns_empty_on_non_windows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Linux")
        result = _detect_windows_devices(run=lambda script: "[]")
        assert result == []

    def test_parses_a_json_array_of_devices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Windows")
        fixture = (
            '[{"FriendlyName":"NVIDIA GeForce RTX 4070 Laptop GPU","Class":"Display",'
            '"Manufacturer":"NVIDIA"},'
            '{"FriendlyName":"NPU Compute Accelerator Device","Class":"ComputeAccelerator",'
            '"Manufacturer":"AMD"}]'
        )
        result = _detect_windows_devices(run=lambda script: fixture)

        assert len(result) == 2
        gpu, npu = result
        assert gpu == Device(
            name="NVIDIA GeForce RTX 4070 Laptop GPU", device_type="gpu", vendor="NVIDIA"
        )
        assert npu == Device(name="NPU Compute Accelerator Device", device_type="npu", vendor="AMD")

    def test_recognizes_the_neuralprocessors_class_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Some vendors' drivers report this class instead of the
        # ComputeAccelerator class this project's own NPU actually uses.
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Windows")
        fixture = (
            '[{"FriendlyName":"Intel AI Boost","Class":"NeuralProcessors","Manufacturer":"Intel"}]'
        )
        result = _detect_windows_devices(run=lambda script: fixture)
        assert result == [Device(name="Intel AI Boost", device_type="npu", vendor="Intel")]

    def test_powershell_unwraps_a_single_result_to_a_bare_object(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # ConvertTo-Json omits the array wrapper when exactly one
        # object matches -- a real PowerShell quirk, not hypothetical.
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Windows")
        fixture = (
            '{"FriendlyName":"AMD Radeon(TM) 890M Graphics","Class":"Display","Manufacturer":"AMD"}'
        )
        result = _detect_windows_devices(run=lambda script: fixture)
        assert result == [
            Device(name="AMD Radeon(TM) 890M Graphics", device_type="gpu", vendor="AMD")
        ]

    def test_ignores_unrecognized_pnp_classes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Windows")
        fixture = (
            '[{"FriendlyName":"USB Input Device","Class":"HIDClass","Manufacturer":"Microsoft"}]'
        )
        result = _detect_windows_devices(run=lambda script: fixture)
        assert result == []

    def test_empty_output_produces_no_devices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Windows")
        result = _detect_windows_devices(run=lambda script: "")
        assert result == []

    def test_malformed_json_degrades_to_no_devices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Windows")
        result = _detect_windows_devices(run=lambda script: "not json")
        assert result == []

    def test_powershell_failure_degrades_to_no_devices(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Windows")

        def failing_run(script: str) -> str:
            raise subprocess.CalledProcessError(1, "powershell")

        result = _detect_windows_devices(run=failing_run)
        assert result == []

    def test_powershell_not_found_degrades_to_no_devices(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Windows")

        def missing_powershell(script: str) -> str:
            raise FileNotFoundError("powershell not on PATH")

        result = _detect_windows_devices(run=missing_powershell)
        assert result == []

    def test_missing_friendly_name_falls_back_to_a_placeholder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Windows")
        fixture = '[{"Class":"Display","Manufacturer":"NVIDIA"}]'
        result = _detect_windows_devices(run=lambda script: fixture)
        assert result[0].name == "Unknown device"


class TestAvailableProviders:
    def test_returns_the_real_installed_providers(self) -> None:
        # onnxruntime is genuinely installed in the dev extra -- this
        # exercises the real import path, not a fake.
        providers = available_providers()
        assert "CPUExecutionProvider" in providers

    def test_returns_empty_tuple_when_onnxruntime_is_not_installed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "onnxruntime", None)
        assert available_providers() == ()


class TestProvidersFor:
    def test_cpu_provider_matches_cpu_devices_only(self) -> None:
        providers = ("CPUExecutionProvider", "DmlExecutionProvider")
        assert _providers_for("cpu", providers) == ("CPUExecutionProvider",)

    def test_directml_matches_both_gpu_and_npu(self) -> None:
        providers = ("DmlExecutionProvider",)
        assert _providers_for("gpu", providers) == ("DmlExecutionProvider",)
        assert _providers_for("npu", providers) == ("DmlExecutionProvider",)

    def test_unrecognized_provider_matches_nothing(self) -> None:
        assert _providers_for("npu", ("SomeFutureExecutionProvider",)) == ()

    def test_no_providers_available_yields_empty(self) -> None:
        assert _providers_for("npu", ()) == ()


_NPU_ONLY_FIXTURE = (
    '[{"FriendlyName":"NPU Compute Accelerator Device","Class":"ComputeAccelerator",'
    '"Manufacturer":"AMD"}]'
)


class TestDetectDevices:
    def test_always_includes_a_cpu_device(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Linux")
        devices = detect_devices(run_powershell=lambda script: "[]")
        assert any(d.device_type == "cpu" for d in devices)

    def test_annotates_devices_with_matching_providers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Windows")
        monkeypatch.setattr(
            "npu_bench.devices.available_providers",
            lambda: ("CPUExecutionProvider", "DmlExecutionProvider"),
        )

        devices = detect_devices(run_powershell=lambda script: _NPU_ONLY_FIXTURE)

        cpu = next(d for d in devices if d.device_type == "cpu")
        npu = next(d for d in devices if d.device_type == "npu")
        assert cpu.providers == ("CPUExecutionProvider",)
        assert npu.providers == ("DmlExecutionProvider",)

    def test_a_detected_device_with_no_matching_provider_has_an_empty_providers_tuple(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("npu_bench.devices.platform.system", lambda: "Windows")
        monkeypatch.setattr(
            "npu_bench.devices.available_providers", lambda: ("CPUExecutionProvider",)
        )

        devices = detect_devices(run_powershell=lambda script: _NPU_ONLY_FIXTURE)

        npu = next(d for d in devices if d.device_type == "npu")
        assert npu.providers == ()
