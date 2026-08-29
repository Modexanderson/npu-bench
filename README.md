# npu-bench

Benchmarking toolkit for AMD/Intel NPUs and other on-device AI
accelerators, built on [ONNX Runtime](https://onnxruntime.ai). Runs a
model across whatever execution providers are available on the
machine -- NPU, GPU, CPU -- and reports latency, throughput, and
memory side by side.

> **Status:** early but functional. `devices`, `models`, and `run`
> all work end-to-end on CPU and GPU. NPU benchmarking via DirectML
> doesn't work yet on the standard PyPI packages -- see below.

## Why ONNX Runtime + DirectML, not a vendor SDK

NPU access on Windows generally comes through one of two paths:

- **A vendor SDK**, e.g. [AMD's Ryzen AI Software](https://ryzenai.docs.amd.com/en/latest/),
  which registers ONNX Runtime's Vitis AI execution provider. It's the
  deepest integration for AMD's XDNA NPUs specifically, but it's a
  separate install with its own drivers, and it only covers AMD.
- **[DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)**,
  a DirectX 12-based ML library that ONNX Runtime exposes as the
  `DmlExecutionProvider`. It's just a `pip install`, and in principle
  it works across AMD, Intel, and Qualcomm NPUs (and GPUs) through one
  common API, via a `device_filter` option (`"npu"`, `"gpu"`, or
  `"any"`).

For a benchmarking tool meant to compare devices across vendors
without asking users to install a different SDK per chip, DirectML
looked like the right default going in on Day 1 -- Day 4 found a real
gap in that plan (see below), so a vendor-SDK backend (starting with
Vitis AI, since that's the hardware this project is developed and
tested on) has moved from "nice to add later" to "probably necessary
for NPU support to actually work."

```python
import onnxruntime as ort

session = ort.InferenceSession(
    "model.onnx",
    providers=[("DmlExecutionProvider", {"device_filter": "gpu"})],
)
```

Two real constraints, both found by actually running against this
machine's hardware rather than trusting documentation:

- The DirectML execution provider doesn't support ONNX Runtime's
  memory pattern optimization or parallel execution --
  `enable_mem_pattern` and `execution_mode` need to be set accordingly
  on the session options, or session creation errors out. `npu-bench`
  handles this internally (`runner.py`).
- **`device_filter: "npu"` (and `"any"`) don't actually work with the
  standard `onnxruntime-directml` PyPI package.** They're rejected
  with `Invalid Filter provided for DirectML EP device selection` --
  NPU-targeted filtering needs an `ENABLE_NPU_ADAPTER_ENUMERATION`
  build that isn't what ships on PyPI as of onnxruntime-directml
  1.24.4 (confirmed empirically, and consistent with
  [microsoft/DirectML#362](https://github.com/microsoft/DirectML/issues/362)).
  Only `"gpu"` is accepted. Worse: ONNX Runtime doesn't raise when
  this happens -- it logs a warning and silently falls back to
  `CPUExecutionProvider`, so a naive benchmark would report a CPU run
  as if it were an NPU one. `npu-bench` checks
  `session.get_providers()` after creation and raises rather than
  reporting a misleading result. Practically, this means
  `npu-bench run --device npu` doesn't currently work on a DirectML-only
  setup -- reaching this machine's actual NPU will need the Vitis AI
  execution provider instead (Day 5).

## Installation

`onnxruntime` and `onnxruntime-directml` both provide the same
`onnxruntime` module and can't be installed together, so `npu-bench`
doesn't pick one for you -- install whichever matches what you want to
benchmark:

```bash
# CPU baseline only, any OS
pip install npu-bench[cpu]

# NPU/GPU via DirectML, Windows only
pip install npu-bench[directml]
```

## Usage

```bash
npu-bench devices               # list available compute devices and execution providers
npu-bench models list           # list the built-in model zoo
npu-bench models download NAME  # download and verify a model, caching it in ~/.npu-bench/models
npu-bench run --model NAME --device cpu   # benchmark a zoo model or file path
```

The model zoo currently has four entries -- `mobilenetv2`, `resnet50`,
`bert-tiny` (a small BERT with random weights, useful for
latency/throughput timing even though its outputs aren't meaningful),
and `whisper-tiny` (audio encoder only). Every download is verified by
SHA256 against a hash recorded in `models.py`, checked against the
actual published file -- not copied from documentation.

`run` output on this machine (`--device gpu`, RTX 4070 Laptop GPU via DirectML):

```
         npu-bench: bert-tiny on
         DmlExecutionProvider
+-------------------------------------+
| Metric       |                Value |
|--------------+----------------------|
| Device       |                  GPU |
| Warmup runs  |                    2 |
| Timed runs   |                    5 |
| Mean latency |              7.69 ms |
| p50 latency  |              7.73 ms |
| p95 latency  |              9.44 ms |
| p99 latency  |              9.53 ms |
| Min / Max    |       5.63 / 9.55 ms |
| Throughput   | 130.0 inferences/sec |
+-------------------------------------+
```

`--device npu` currently fails with a clear error instead of a result
-- see "Why ONNX Runtime + DirectML" above.

`devices` output on a Ryzen AI 9 HX 370 with `onnxruntime-directml` installed:

```
                          npu-bench: detected devices
+-----------------------------------------------------------------------------+
| Type | Name                                 | Vendor        | Execution... |
|------+--------------------------------------+---------------+--------------|
| NPU  | NPU Compute Accelerator Device       | AMD           | DmlExecu...  |
| GPU  | NVIDIA GeForce RTX 4070 Laptop GPU    | NVIDIA        | DmlExecu...  |
| GPU  | AMD Radeon(TM) 890M Graphics          | AMD           | DmlExecu...  |
| CPU  | AMD64 Family 26 Model 36 Stepping 0   | -             | CPUExecu...  |
+-----------------------------------------------------------------------------+
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

MIT
