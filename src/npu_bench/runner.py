"""The benchmark runner: load a model on a chosen device, warm up,
then time a fixed number of inference runs and report latency
percentiles and throughput.

Input generation is deliberately model-agnostic: rather than hardcode
per-model input shapes (fragile, and wrong the moment a different
model gets benchmarked), inputs are built by introspecting the
session's own declared input shapes and dtypes (`session.get_inputs()`)
and substituting a concrete size for any dynamic/symbolic dimension.
This works for MobileNet's single image tensor, BERT's three int64
tensors, or anything else with the same handful of lines.

When a device type has more than one candidate execution provider
(see _PROVIDER_PRIORITY), each is tried in preference order and
verified the same way Day 4 established -- actually activating, not
just accepted without complaint -- falling through to the next
candidate on failure rather than giving up after the first one. This
is deliberately scoped to candidates *for the same requested device
type*: a failed NPU run reports NPU execution providers that didn't
work, it never silently substitutes a GPU or CPU result for a
benchmark the caller asked to run on NPU.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class BenchmarkError(RuntimeError):
    """Raised when a benchmark can't run at all -- no matching device,
    no matching execution provider, or the session/inference calls
    themselves fail. Not raised for slow-but-successful runs."""


class InferenceSession(Protocol):
    """The subset of onnxruntime.InferenceSession this module actually
    uses -- lets tests supply a fake session with no onnxruntime
    dependency and no real model file."""

    def get_inputs(self) -> list[Any]: ...
    def run(self, output_names: list[str] | None, input_feed: dict[str, Any]) -> list[Any]: ...


_ONNX_DTYPE_TO_NUMPY: dict[str, Any] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(int16)": np.int16,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}


def _concrete_dim(dim: object, default: int = 1) -> int:
    """ONNX Runtime reports a dynamic axis as a non-positive int, a
    symbolic name string, or None depending on how the model was
    exported -- treat anything that isn't a genuine positive size as
    "pick something reasonable"."""
    return dim if isinstance(dim, int) and dim > 0 else default


def _is_dynamic_dim(dim: object) -> bool:
    """True for a symbolic/non-positive axis -- the same test
    _concrete_dim uses to decide whether to substitute a size,
    exposed separately so generate_dummy_inputs can tell "this model's
    batch axis is genuinely dynamic" from "it's fixed, leave it
    alone"."""
    return not (isinstance(dim, int) and dim > 0)


def generate_dummy_inputs(
    session: InferenceSession, *, batch_size: int = 1
) -> dict[str, np.ndarray]:
    """Builds a random input feed matching `session`'s declared input
    shapes and dtypes. Good enough for timing (garbage-in latency is
    the same as real-input latency for almost every op ONNX Runtime
    ships), not for checking the model's actual output.

    Integer inputs get values from {0, 1} regardless of what the
    tensor is actually for. A wider range once caused a real failure
    against bert-tiny: an int64 "token_type_ids" input is an index
    into an embedding table, and that table's size isn't visible from
    get_inputs() at all (it's an internal weight shape, not part of
    the input's declared shape/type) -- a value valid for one model's
    table is out of bounds for another's. {0, 1} is safe against any
    real embedding table (nothing meaningful has fewer than 2 rows)
    and costs nothing extra: a Gather op's latency doesn't depend on
    which valid index it looks up.

    `batch_size` overrides axis 0 of every input -- but only when that
    axis is actually dynamic in the model (verified on the real
    mobilenetv2/bert-tiny zoo entries: both declare axis 0 as the
    symbolic name "batch_size", not a fixed int). A model that baked
    in a fixed batch dimension keeps its own value instead of being
    forced to a size it was never exported to accept.
    """
    feed: dict[str, np.ndarray] = {}
    for node in session.get_inputs():
        dims = list(node.shape)
        if dims and _is_dynamic_dim(dims[0]):
            dims[0] = batch_size
        shape = tuple(_concrete_dim(dim) for dim in dims)
        dtype = _ONNX_DTYPE_TO_NUMPY.get(node.type, np.float32)

        if dtype == np.bool_ or np.issubdtype(dtype, np.integer):
            data = np.random.randint(0, 2, size=shape).astype(dtype)
        else:
            data = np.random.rand(*shape).astype(dtype)

        feed[node.name] = data
    return feed


def measure_process_memory_mb() -> float | None:
    """Resident set size of the current process, in MB. None if
    psutil isn't installed."""
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / (1024 * 1024)


def _run_nvidia_smi(args: list[str]) -> str:
    import subprocess

    return subprocess.run(args, capture_output=True, text=True, timeout=5).stdout


def measure_nvidia_gpu_power_w(run: Callable[[list[str]], str] = _run_nvidia_smi) -> float | None:
    """Current power draw of the first NVIDIA GPU, in watts, via
    `nvidia-smi`. None if nvidia-smi isn't on PATH, times out, or
    returns anything that doesn't parse as a float.

    This is deliberately NVIDIA-only: there's no equivalent
    cross-vendor power-draw API at this level (no pip-installable,
    driver-agnostic way to read AMD/Intel GPU or any NPU power draw),
    so rather than build something that only half-works, this covers
    the one vendor with a straightforward, scriptable tool for it.
    """
    import subprocess

    try:
        output = run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"])
    except (OSError, subprocess.SubprocessError):
        return None

    first_line = output.strip().splitlines()[0] if output.strip() else ""
    try:
        return float(first_line)
    except ValueError:
        return None


@dataclass(frozen=True)
class BenchmarkResult:
    model: str
    device: str
    provider: str
    warmup_runs: int
    #: One entry per timed run, in order -- everything else on this
    #: class is derived from this.
    latencies_ms: tuple[float, ...]
    #: Resident set size of this process right after the timed runs,
    #: in MB. A simplified stand-in for "peak" memory (a true peak
    #: would need a background sampling thread running throughout the
    #: timed loop) -- None if psutil isn't installed.
    peak_memory_mb: float | None = None
    #: Current draw of the first NVIDIA GPU, in watts, sampled once
    #: after the timed runs via nvidia-smi. None for CPU/NPU
    #: benchmarks, non-NVIDIA GPUs, or when nvidia-smi isn't on PATH --
    #: there's no equivalent cross-vendor power API at this level for
    #: AMD/Intel GPUs or any NPU as of this writing.
    power_draw_w: float | None = None
    #: Batch size each timed run's input feed was built with. Default
    #: 1 keeps existing callers' meaning unchanged -- throughput_ips
    #: scales by this, so a batch-of-8 run at the same per-call
    #: latency as a batch-of-1 run reports 8x the throughput, which is
    #: the actual point of sweeping batch sizes (see sweep_batch_sizes).
    batch_size: int = 1

    @property
    def timed_runs(self) -> int:
        return len(self.latencies_ms)

    @property
    def mean_ms(self) -> float:
        return statistics.fmean(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def min_ms(self) -> float:
        return min(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def max_ms(self) -> float:
        return max(self.latencies_ms) if self.latencies_ms else 0.0

    def _percentile(self, p: float) -> float:
        # Linear-interpolation percentile (the same method NumPy's
        # default and Excel use) -- avoids a numpy dependency for one
        # calculation, but matches what people expect from "p95".
        ordered = sorted(self.latencies_ms)
        if not ordered:
            return 0.0
        rank = (len(ordered) - 1) * p
        lower = int(rank)
        upper = min(lower + 1, len(ordered) - 1)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)

    @property
    def p50_ms(self) -> float:
        return self._percentile(0.50)

    @property
    def p95_ms(self) -> float:
        return self._percentile(0.95)

    @property
    def p99_ms(self) -> float:
        return self._percentile(0.99)

    @property
    def throughput_ips(self) -> float:
        """Inferences per second: batch_size inferences complete every
        mean_ms, so a batch-of-8 run finishing in the same time as a
        batch-of-1 run reports 8x the throughput. Still a single-
        stream, non-concurrent measurement -- not a saturation/max-
        throughput figure across concurrent requests."""
        return (self.batch_size * 1000.0 / self.mean_ms) if self.mean_ms > 0 else 0.0


#: Preference order when more than one execution provider can target
#: the same device type. Lower sorts first. Vendor-specific NPU/GPU
#: EPs (when actually installed) are preferred over DirectML, since
#: DirectML's device_filter for 'npu'/'any' is not supported by the
#: standard onnxruntime-directml PyPI build as of 1.24.4 -- verified
#: on real hardware, see _default_create_session's doc comment.
_PROVIDER_PRIORITY = {
    "VitisAIExecutionProvider": 0,
    "CUDAExecutionProvider": 0,
    "ROCMExecutionProvider": 0,
    "DmlExecutionProvider": 1,
    "CPUExecutionProvider": 2,
}


def _ordered_candidates(providers: tuple[str, ...]) -> list[str]:
    return sorted(providers, key=lambda p: _PROVIDER_PRIORITY.get(p, 1))


def _default_create_session(model_path: str, provider: str, device_type: str) -> InferenceSession:
    import onnxruntime as ort

    sess_options = ort.SessionOptions()
    if provider == "DmlExecutionProvider":
        # DirectML doesn't support these -- session creation raises if
        # they're left at their defaults. Verified during Day 1
        # research (see README's "Why ONNX Runtime + DirectML" section).
        sess_options.enable_mem_pattern = False
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        provider_spec: str | tuple[str, dict[str, str]] = (
            provider,
            {"device_filter": device_type},
        )
    else:
        provider_spec = provider

    session = ort.InferenceSession(model_path, sess_options=sess_options, providers=[provider_spec])

    # ONNX Runtime doesn't raise when a requested provider can't be
    # used -- it logs a warning to stderr and silently falls back
    # (verified on real hardware: 'npu'/'any' device_filter values are
    # rejected by the standard onnxruntime-directml PyPI build, which
    # isn't compiled with NPU adapter enumeration, and the session
    # still comes back successfully, just running on CPU). Reporting
    # that as a successful "npu" or "gpu" benchmark would be actively
    # misleading, so check what's actually active before trusting it.
    active_providers = session.get_providers()
    if provider not in active_providers:
        raise BenchmarkError(
            f"Requested {provider!r} but ONNX Runtime silently fell back to "
            f"{active_providers!r}. For DirectML, this usually means the installed "
            f"onnxruntime-directml build doesn't support device_filter={device_type!r} "
            "-- NPU-targeted filtering needs an NPU-adapter-enumeration build that "
            "isn't in the standard PyPI package as of onnxruntime-directml 1.24.4."
        )
    return session


def run_benchmark(
    model_path: str | Path,
    device_type: str,
    *,
    warmup: int = 5,
    iterations: int = 20,
    batch_size: int = 1,
    devices: list | None = None,
    create_session: Callable[[str, str, str], InferenceSession] = _default_create_session,
    generate_inputs: Callable[[InferenceSession], dict[str, Any]] | None = None,
    measure_memory: Callable[[], float | None] = measure_process_memory_mb,
    measure_power: Callable[[], float | None] = measure_nvidia_gpu_power_w,
) -> BenchmarkResult:
    """Benchmarks `model_path` on `device_type` ("npu", "gpu", or
    "cpu"), warming up `warmup` times (untimed) before timing
    `iterations` individually-measured runs.

    `devices` defaults to a real `detect_devices()` call; injectable so
    tests don't need real hardware. `create_session`/`generate_inputs`
    are injectable the same way, so the timing loop and stats above
    are fully testable without onnxruntime or a real model file.
    `measure_power` is only called for a GPU benchmark -- power draw
    of "the GPU" isn't a meaningful question for a CPU or NPU run.

    `generate_inputs`, when not overridden, defaults to
    `generate_dummy_inputs` called with `batch_size` -- kept as a
    1-argument callable (taking just the session) rather than folding
    batch_size into its own signature, so existing callers that inject
    a custom 1-argument generator don't need to change.
    """
    build_inputs = generate_inputs or (lambda s: generate_dummy_inputs(s, batch_size=batch_size))
    if devices is None:
        from npu_bench.devices import detect_devices

        devices = detect_devices()

    matching = [d for d in devices if d.device_type == device_type]
    if not matching:
        raise BenchmarkError(f"No {device_type} device detected on this machine.")

    providers = matching[0].providers
    if not providers:
        raise BenchmarkError(
            f"A {device_type} device was detected, but no matching ONNX Runtime "
            "execution provider is installed for it."
        )

    session: InferenceSession | None = None
    provider: str | None = None
    failures: list[str] = []
    for candidate in _ordered_candidates(providers):
        try:
            session = create_session(str(model_path), candidate, device_type)
            provider = candidate
            break
        except BenchmarkError as error:
            failures.append(f"{candidate}: {error}")

    if session is None or provider is None:
        tried = "\n".join(f"  - {failure}" for failure in failures)
        raise BenchmarkError(
            f"No execution provider for {device_type!r} actually activated. Tried:\n{tried}"
        )

    inputs = build_inputs(session)

    for _ in range(warmup):
        session.run(None, inputs)

    latencies_ms = []
    for _ in range(iterations):
        start = time.perf_counter()
        session.run(None, inputs)
        latencies_ms.append((time.perf_counter() - start) * 1000)

    return BenchmarkResult(
        model=str(model_path),
        device=device_type,
        provider=provider,
        warmup_runs=warmup,
        latencies_ms=tuple(latencies_ms),
        peak_memory_mb=measure_memory(),
        power_draw_w=measure_power() if device_type == "gpu" else None,
        batch_size=batch_size,
    )


def compare_devices(
    model_path: str | Path,
    device_types: tuple[str, ...] = ("npu", "gpu", "cpu"),
    *,
    warmup: int = 5,
    iterations: int = 20,
    devices: list | None = None,
    create_session: Callable[[str, str, str], InferenceSession] = _default_create_session,
    generate_inputs: Callable[[InferenceSession], dict[str, Any]] = generate_dummy_inputs,
    measure_memory: Callable[[], float | None] = measure_process_memory_mb,
    measure_power: Callable[[], float | None] = measure_nvidia_gpu_power_w,
) -> dict[str, BenchmarkResult | BenchmarkError]:
    """Benchmarks `model_path` on every device type in `device_types`,
    returning a result (or, for a device that doesn't work, the
    BenchmarkError explaining why) for each -- never raises itself.

    One device type failing (most machines won't have a working NPU
    path today -- see Day 5) shouldn't stop the others from being
    compared, so a bad outcome is a value in the returned dict, not an
    exception that aborts the whole comparison.

    Detects devices once and reuses that list across every device
    type, rather than letting each run_benchmark call shell out to
    PowerShell again.
    """
    if devices is None:
        from npu_bench.devices import detect_devices

        devices = detect_devices()

    results: dict[str, BenchmarkResult | BenchmarkError] = {}
    for device_type in device_types:
        try:
            results[device_type] = run_benchmark(
                model_path,
                device_type,
                warmup=warmup,
                iterations=iterations,
                devices=devices,
                create_session=create_session,
                generate_inputs=generate_inputs,
                measure_memory=measure_memory,
                measure_power=measure_power,
            )
        except BenchmarkError as error:
            results[device_type] = error
    return results


def sweep_batch_sizes(
    model_path: str | Path,
    device_type: str,
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    *,
    warmup: int = 5,
    iterations: int = 20,
    devices: list | None = None,
    create_session: Callable[[str, str, str], InferenceSession] = _default_create_session,
    generate_inputs: Callable[[InferenceSession], dict[str, Any]] | None = None,
    measure_memory: Callable[[], float | None] = measure_process_memory_mb,
    measure_power: Callable[[], float | None] = measure_nvidia_gpu_power_w,
) -> list[BenchmarkResult]:
    """Benchmarks `model_path` on `device_type` at each size in
    `batch_sizes`, so the caller can find the batch size with the best
    throughput for this model/device pair rather than guessing at one.

    Larger batches typically raise per-call latency but improve
    throughput, up to some point where the device saturates and
    throughput plateaus or regresses -- which batch size that point
    falls at isn't knowable without measuring it per model/device.

    Unlike compare_devices, a batch size that fails to run propagates
    as a BenchmarkError and aborts the whole sweep rather than being
    recorded per-entry and skipped. The two failure modes aren't
    equivalent: compare_devices tolerates a device that's *expected*
    to often not work (most machines don't have a working NPU path
    today, see Day 5), where silently reporting the working devices is
    still useful. A batch size failing here means something is
    actually wrong (see generate_dummy_inputs' note on fixed batch
    dimensions) -- silently dropping it from a sweep meant to find the
    *best* size risks reporting a worse size as the winner without
    any indication a better candidate was silently skipped.
    """
    if devices is None:
        from npu_bench.devices import detect_devices

        devices = detect_devices()

    return [
        run_benchmark(
            model_path,
            device_type,
            warmup=warmup,
            iterations=iterations,
            batch_size=batch_size,
            devices=devices,
            create_session=create_session,
            generate_inputs=generate_inputs,
            measure_memory=measure_memory,
            measure_power=measure_power,
        )
        for batch_size in batch_sizes
    ]
