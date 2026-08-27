# npu-bench

Benchmarking toolkit for AMD/Intel NPUs and other on-device AI
accelerators, built on [ONNX Runtime](https://onnxruntime.ai). Runs a
model across whatever execution providers are available on the
machine -- NPU, GPU, CPU -- and reports latency, throughput, and
memory side by side.

> **Status:** early. Device detection (`npu-bench devices`) works;
> actual benchmarking (`npu-bench run`) lands over the next few days.

## Why ONNX Runtime + DirectML, not a vendor SDK

NPU access on Windows generally comes through one of two paths:

- **A vendor SDK**, e.g. [AMD's Ryzen AI Software](https://ryzenai.docs.amd.com/en/latest/),
  which registers ONNX Runtime's Vitis AI execution provider. It's the
  deepest integration for AMD's XDNA NPUs specifically, but it's a
  separate install with its own drivers, and it only covers AMD.
- **[DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)**,
  a DirectX 12-based ML library that ONNX Runtime exposes as the
  `DmlExecutionProvider`. It's just a `pip install`, and it works
  across AMD, Intel, and Qualcomm NPUs (and GPUs) through one common
  API, via a `device_filter` option (`"npu"`, `"gpu"`, or `"any"`).

For a benchmarking tool meant to compare devices across vendors
without asking users to install a different SDK per chip, DirectML is
the right default. A vendor-SDK backend (starting with Vitis AI, since
that's the hardware this project is developed and tested on) is worth
adding later as an optional, deeper-optimization path -- not the
default one.

```python
import onnxruntime as ort

session = ort.InferenceSession(
    "model.onnx",
    providers=[("DmlExecutionProvider", {"device_filter": "npu"})],
)
```

One real constraint worth flagging early: the DirectML execution
provider doesn't support ONNX Runtime's memory pattern optimization or
parallel execution -- `enable_mem_pattern` and `execution_mode` need
to be set accordingly on the session options, or session creation
errors out. `npu-bench` handles this internally once the benchmark
runner lands (Day 4).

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
npu-bench run                   # benchmark a model (--model, --device) -- not implemented yet
```

The model zoo currently has four entries -- `mobilenetv2`, `resnet50`,
`bert-tiny` (a small BERT with random weights, useful for
latency/throughput timing even though its outputs aren't meaningful),
and `whisper-tiny` (audio encoder only). Every download is verified by
SHA256 against a hash recorded in `models.py`, checked against the
actual published file -- not copied from documentation.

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
