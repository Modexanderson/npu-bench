"""Precision comparison: FP32 vs FP16 vs INT8 on a given device.

FP16 conversion is on-the-fly (via `onnxconverter-common`) and is
best-effort -- it genuinely doesn't work for every model
architecture. Verified directly, not assumed: `mobilenetv2` (a plain
CNN) converts and loads cleanly, but `bert-tiny` (a transformer)
produces a model ONNX Runtime refuses to load, with a type mismatch on
a `Cast` node (`/encoder/layer.0/attention/self/Cast`). That's a known
rough edge of this conversion approach for models with explicit
float32 `Cast` ops baked into the graph, not something this project
can paper over generically -- it's reported as a clean per-row failure
instead (see compare_precisions).

INT8 uses the ONNX Model Zoo's own pre-quantized, pre-validated model
files where one is registered for the requested model (currently
`mobilenetv2`/`resnet50` -- see models.py), rather than attempting
on-the-fly INT8 quantization. On-the-fly *static* quantization needs a
representative calibration dataset to mean anything, which this
project doesn't have for arbitrary zoo models; *dynamic* quantization
sidesteps that but has its own accuracy/op-coverage caveats that
haven't been verified here. Reusing an already-validated INT8 file is
the honest choice given that gap.
"""

from __future__ import annotations

from pathlib import Path

from npu_bench.models import DEFAULT_CACHE_DIR, UnknownModelError, get_model
from npu_bench.runner import BenchmarkError, BenchmarkResult, run_benchmark


class QuantizationError(RuntimeError):
    """FP16 conversion couldn't produce a model ONNX Runtime can load,
    or the libraries it needs aren't installed."""


def convert_to_fp16(fp32_path: str | Path, dest: str | Path) -> Path:
    """Converts the ONNX model at `fp32_path` to float16 (keeping its
    declared input/output dtypes as float32, so callers don't need to
    change how they build inputs) and saves it to `dest`.

    Raises QuantizationError if `onnx`/`onnxconverter-common` aren't
    installed, or if the conversion produces a model ONNX Runtime
    can't actually load -- verified to happen for real on some
    architectures (see module docstring), so this is checked by
    actually trying to load the result, not assumed to have worked.
    """
    try:
        import onnx
        from onnxconverter_common import float16
    except ImportError as error:
        raise QuantizationError(
            "FP16 conversion needs the 'quantization' extra: "
            "pip install npu-bench[quantization]"
        ) from error

    dest = Path(dest)
    model = onnx.load(str(fp32_path))
    fp16_model = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(fp16_model, str(dest))

    try:
        import onnxruntime as ort

        ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])
    except Exception as error:
        dest.unlink(missing_ok=True)
        raise QuantizationError(
            f"FP16 conversion produced a model ONNX Runtime can't load: {error}"
        ) from error

    return dest


def compare_precisions(
    model_name: str,
    device_type: str,
    *,
    warmup: int = 5,
    iterations: int = 20,
    devices: list | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    **run_benchmark_kwargs,
) -> dict[str, BenchmarkResult | BenchmarkError]:
    """Benchmarks `model_name` as FP32, FP16, and INT8 on `device_type`,
    returning a result (or the error explaining why) for each -- never
    raises itself.

    `model_name` must be a model-zoo name, not an arbitrary file path:
    FP16 is derived from the zoo's own FP32 file, and INT8 is looked
    up as a separate `f"{model_name}-int8"` zoo entry, so both need
    the zoo's bookkeeping to resolve.

    Not every model has an INT8 zoo entry, and FP16 conversion doesn't
    work for every architecture -- both are reported as a value in the
    returned dict rather than raising, the same tolerant-per-row
    philosophy as compare_devices (an expected, common gap, unlike
    sweep_batch_sizes' batch-size failures, which usually indicate
    something's actually wrong with the request).
    """
    if devices is None:
        from npu_bench.devices import detect_devices

        devices = detect_devices()

    results: dict[str, BenchmarkResult | BenchmarkError] = {}

    # An unknown model_name is a caller error, not a benign gap like
    # "no INT8 variant exists" -- let UnknownModelError propagate.
    fp32_path = get_model(model_name, cache_dir=cache_dir)

    try:
        results["fp32"] = run_benchmark(
            fp32_path,
            device_type,
            warmup=warmup,
            iterations=iterations,
            devices=devices,
            **run_benchmark_kwargs,
        )
    except BenchmarkError as error:
        results["fp32"] = error

    fp16_dest = cache_dir / f"{model_name}-fp16.onnx"
    try:
        if not fp16_dest.exists():
            convert_to_fp16(fp32_path, fp16_dest)
        results["fp16"] = run_benchmark(
            fp16_dest,
            device_type,
            warmup=warmup,
            iterations=iterations,
            devices=devices,
            **run_benchmark_kwargs,
        )
    except (QuantizationError, BenchmarkError) as error:
        fp16_dest.unlink(missing_ok=True)
        results["fp16"] = error

    try:
        int8_path = get_model(f"{model_name}-int8", cache_dir=cache_dir)
        results["int8"] = run_benchmark(
            int8_path,
            device_type,
            warmup=warmup,
            iterations=iterations,
            devices=devices,
            **run_benchmark_kwargs,
        )
    except UnknownModelError:
        results["int8"] = BenchmarkError(f"No INT8 variant registered for {model_name!r}")
    except BenchmarkError as error:
        results["int8"] = error

    return results
