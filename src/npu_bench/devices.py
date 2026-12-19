"""Hardware detection: what compute devices exist, and which ONNX
Runtime execution providers can actually target them.

Two independent questions get combined here, deliberately kept
separate internally:

- **What hardware exists?** On Windows, enumerated via
  ``Get-PnpDevice`` -- Device Manager's own device list, the same data
  Task Manager's Performance tab draws from. Verified against a real
  Ryzen AI 9 HX 370 machine: its NPU shows up with PnP class
  ``ComputeAccelerator`` and friendly name "NPU Compute Accelerator
  Device", *not* the ``NeuralProcessors`` class some documentation
  describes -- so both are checked. GPUs use the well-established
  ``Display`` class.
- **What can ONNX Runtime actually use?** ``onnxruntime.get_available_providers()``
  reports which execution providers are compiled into whatever
  ``onnxruntime``/``onnxruntime-directml`` build is installed. A
  physically-present NPU with no matching provider installed still
  can't be benchmarked, and vice versa.
"""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field

#: PnP device classes that map to a device type this tool cares about.
#: ComputeAccelerator is what this AMD NPU actually reports; other
#: vendors' drivers have been documented using NeuralProcessors --
#: both are checked rather than picking one.
_PNP_CLASS_TO_DEVICE_TYPE = {
    "Display": "gpu",
    "ComputeAccelerator": "npu",
    "NeuralProcessors": "npu",
}

_PNP_QUERY_SCRIPT = (
    "Get-PnpDevice -Class Display,ComputeAccelerator,NeuralProcessors "
    "-ErrorAction SilentlyContinue | "
    "Where-Object Status -eq 'OK' | "
    "Select-Object FriendlyName, Class, Manufacturer | "
    "ConvertTo-Json -Compress"
)

#: Execution providers that can target more than one device type
#: (DirectML picks gpu/npu/any via a device_filter at session-creation
#: time, not something get_available_providers() distinguishes) get
#: attached to every device of a type in this map.
_PROVIDER_DEVICE_TYPES = {
    "CPUExecutionProvider": {"cpu"},
    "DmlExecutionProvider": {"gpu", "npu"},
    "CUDAExecutionProvider": {"gpu"},
    "ROCMExecutionProvider": {"gpu"},
    "VitisAIExecutionProvider": {"npu"},
}


@dataclass(frozen=True)
class Device:
    """A single compute device this machine could benchmark."""

    name: str
    device_type: str  # "cpu" | "gpu" | "npu"
    vendor: str | None = None
    #: ONNX Runtime execution providers that can target this device,
    #: given what's actually installed -- may be empty if hardware was
    #: detected but no matching provider is available.
    providers: tuple[str, ...] = field(default_factory=tuple)


def _run_powershell(script: str) -> str:
    """Runs a PowerShell script and returns its stdout.

    Deliberately does *not* check the process return code: verified on
    real hardware that `Get-PnpDevice -Class A,B,C` exits 1 whenever
    any single requested class doesn't exist on this system (e.g. this
    project's own dev machine has no NeuralProcessors-class device,
    only ComputeAccelerator), even though it still writes complete,
    valid JSON for every class that *does* exist. -ErrorAction
    SilentlyContinue only suppresses non-terminating errors; a bad
    class name apparently raises a terminating one, which still
    propagates to the exit code. The JSON-parsing layer above already
    degrades gracefully on empty/malformed stdout, so a raised
    exception here should only mean "PowerShell itself couldn't run"
    (missing executable, timeout) -- not "this call returned
    nonzero."
    """
    result = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return result.stdout


def _detect_windows_devices(run: Callable[[str], str]) -> list[Device]:
    if platform.system() != "Windows":
        return []

    try:
        output = run(_PNP_QUERY_SCRIPT)
    except (OSError, subprocess.SubprocessError):
        return []

    output = output.strip()
    if not output:
        return []

    try:
        raw = json.loads(output)
    except json.JSONDecodeError:
        return []

    # ConvertTo-Json returns a bare object (not a list) when exactly
    # one device matches, and PowerShell's JSON serializer omits the
    # array wrapper in that case.
    entries = [raw] if isinstance(raw, dict) else raw

    devices = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        device_type = _PNP_CLASS_TO_DEVICE_TYPE.get(entry.get("Class", ""))
        if device_type is None:
            continue
        devices.append(
            Device(
                name=entry.get("FriendlyName") or "Unknown device",
                device_type=device_type,
                vendor=entry.get("Manufacturer") or None,
            )
        )
    return devices


def _cpu_device() -> Device:
    name = platform.processor() or platform.machine() or "CPU"
    return Device(name=name, device_type="cpu")


def available_providers() -> tuple[str, ...]:
    """ONNX Runtime execution providers compiled into whatever
    onnxruntime build is installed. Empty if onnxruntime isn't
    installed at all -- npu-bench doesn't require it at install time
    (see pyproject.toml)."""
    try:
        import onnxruntime as ort
    except ImportError:
        return ()
    return tuple(ort.get_available_providers())


def _providers_for(device_type: str, providers: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(p for p in providers if device_type in _PROVIDER_DEVICE_TYPES.get(p, set()))


def detect_devices(*, run_powershell: Callable[[str], str] = _run_powershell) -> list[Device]:
    """Detects the CPU, GPUs, and NPUs on this machine, and annotates
    each with the ONNX Runtime execution providers that can target it.

    Always returns at least a CPU entry. GPU/NPU detection is
    Windows-only for now (see module docstring) -- on other platforms,
    or if PowerShell enumeration fails, only the CPU entry is
    returned rather than raising.
    """
    providers = available_providers()
    raw_devices = [_cpu_device(), *_detect_windows_devices(run_powershell)]
    return [
        Device(
            name=device.name,
            device_type=device.device_type,
            vendor=device.vendor,
            providers=_providers_for(device.device_type, providers),
        )
        for device in raw_devices
    ]
