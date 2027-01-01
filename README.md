# npu-bench

[![CI](https://github.com/Modexanderson/npu-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Modexanderson/npu-bench/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](#license)

Benchmarking toolkit for AMD/Intel NPUs and other on-device AI
accelerators, built on [ONNX Runtime](https://onnxruntime.ai). Runs a
model across whatever execution providers are available on the
machine -- NPU, GPU, CPU -- and reports latency, throughput, and
memory side by side.

> **Status:** early but functional. `devices`, `models`, and `run`
> all work end-to-end on CPU and GPU. NPU benchmarking via DirectML
> doesn't work yet on the standard PyPI packages -- see below.

## Quickstart

```bash
pip install npu-bench[cpu]
npu-bench models download mobilenetv2
npu-bench run --model mobilenetv2 --device cpu
```

That's a real benchmark result in three commands, no model files or
device setup of your own needed -- `mobilenetv2` is pulled from the
built-in model zoo and verified by checksum. Swap in `[directml]`
instead of `[cpu]` (Windows only) and `--device gpu` to benchmark a
GPU via DirectML. See [Installation](#installation) and
[Usage](#usage) below for the rest of the extras and commands.

## Supported hardware

What actually works today, found by running against real hardware
rather than trusting vendor docs -- see the investigation notes below
each row:

| Vendor            | Device | Path                                    | Status |
|-------------------|--------|------------------------------------------|--------|
| Any                | CPU    | `CPUExecutionProvider`                   | ✅ Works |
| NVIDIA             | GPU    | `DmlExecutionProvider`                   | ✅ Works |
| AMD                | GPU (iGPU) | `DmlExecutionProvider`               | ✅ Works (verified: Radeon 890M) |
| Intel / Qualcomm   | GPU    | `DmlExecutionProvider`                   | ❓ Untested, same code path as above |
| AMD                | NPU (XDNA) | `DmlExecutionProvider`               | ❌ Not yet -- see [below](#why-onnx-runtime--directml-not-a-vendor-sdk) |
| AMD                | NPU (XDNA) | `VitisAIExecutionProvider` via Windows ML | ⚠️ Installs and registers, but claims zero nodes without AMD's proprietary Ryzen AI SDK -- see [Day 14](#day-14-revisiting-windows-ml----the-package-identity-wall-falls-a-new-one-appears) |
| Intel              | NPU    | `DmlExecutionProvider`                   | ❓ Untested, likely blocked by the same PyPI `device_filter` limitation as AMD |

`npu-bench devices` tells you what it actually finds and can target on
your machine -- the table above is this project's own hardware (a
Ryzen AI 9 HX 370 laptop with an RTX 4070), not a guarantee for yours.
See [docs/hardware-compatibility.md](docs/hardware-compatibility.md)
for the detailed version (what's verified vs. inferred vs. untested,
and how to report your own hardware).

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

### Day 5: the Vitis AI EP, Windows ML, and why NPU still doesn't work by default

The obvious next step -- install AMD's Ryzen AI SDK and use
`VitisAIExecutionProvider` directly -- ran into a genuinely moving
target. As of December 2026, AMD and Microsoft are mid-transition from
the old model (a separately-distributed `onnxruntime_vitisai` wheel
that plain Python scripts could use directly) to **Windows ML**, which
distributes execution providers as Windows-managed components via
`Microsoft.Windows.AI.MachineLearning.ExecutionProviderCatalog` and
`pip install onnxruntime-windowsml`. This machine already has the
Vitis AI EP installed at the OS level (`Get-AppxPackage` shows
`WindowsWorkload.EP.AMD.VitisAI.1.8`), so the catalog approach was
worth trying.

It doesn't work from this CLI, and the reason is specific enough to be
worth recording: `ExecutionProviderCatalog.get_default()` raises
`OSError: [WinError -2147009196] The process has no package identity`.
Windows ML's catalog API requires the calling process to have MSIX
package identity, which a plain `python.exe` run from a virtualenv
doesn't have. At the time, giving an unpackaged CLI tool package
identity looked like it would mean signing and registering a sparse
MSIX package -- real, separate work disproportionate to what Day 5
could reasonably take on. **That assumption turned out to be wrong --
see Day 14 below, which revisits this with the actual missing piece.**

Given that, `npu-bench` auto-selects the best *actually-working*
provider for a requested device type rather than assuming one SDK is
present: `runner.py` tries candidates in priority order (a
vendor-specific EP like `VitisAIExecutionProvider`, `CUDAExecutionProvider`,
or `ROCMExecutionProvider` first, DirectML second, CPU last),
verifying each one the same way Day 4 established -- actually
activating, not just accepted without complaint -- and falling
through to the next candidate rather than giving up after the first
failure. On a machine with a working Vitis AI EP install (the classic
wheel-based one, not Windows ML), this means `--device npu` would just
work; on this machine, every NPU candidate currently fails to
activate, and the error says exactly which ones were tried and why.

### Day 14: revisiting Windows ML -- the package-identity wall falls, a new one appears

Scheduled to validate benchmarks on this machine's real NPU. Before
accepting Day 5's conclusion as final, re-checked it against current
reality rather than assuming four months (and several `onnxruntime-*`
point releases) changed nothing -- they hadn't changed the DirectML
story (`device_filter='npu'` still fails identically on the latest
`onnxruntime-directml` 1.24.4), but they *had* changed the Windows ML
one.

The package-identity wall doesn't need a signed MSIX install after
all -- it needs one more pip package Day 5 didn't know to look for:
`wasdk-Microsoft.Windows.ApplicationModel.DynamicDependency.Bootstrap`.
Wrapping the Windows ML calls in its `initialize()` context manager
grants an ordinary unpackaged `python.exe` the package identity
`ExecutionProviderCatalog.get_default()` needs, and it then works
cleanly: `find_all_providers()` lists real vendor EPs, including
`VitisAIExecutionProvider` for this machine's AMD NPU. Getting the
matching `winrt-Windows.Foundation`/`winrt-Windows.Foundation.Collections`
versions installed took some trial and error -- pip's resolver picked
the newest release of each by default, which conflicted with the
`winrt-runtime~=3.2.1.0` pin `wasdk-Microsoft.Windows.AI.MachineLearning`
already required; pinning all of them to the matching `3.2.1` line
fixed it.

From there, `provider.ensure_ready_async().get()` genuinely downloaded
and installed AMD's real NPU execution provider package (over 700MB,
via Windows ML's on-demand MSIX delivery) onto this machine, landing at
`C:\Program Files\WindowsApps\Microsoft.WinML.AMD.NPU.EP.Framework...\`,
and `onnxruntime.register_execution_provider_library()` picked it up --
`VitisAIExecutionProvider` appeared in `get_available_providers()` for
the first time all project.

It still doesn't run a model, though, and this time the reason is a
different one: creating a session with
`providers=['VitisAIExecutionProvider']` places every node on
`CPUExecutionProvider` anyway -- no error, no warning, even at ONNX
Runtime's most verbose logging level. The installed EP package's
contents point at why: alongside `onnxruntime_vitisai_ep.dll` it ships
`dyn_dispatch_core.dll`, `me_aie4.dll`, and `waic_mlir.dll` -- AMD's own
NPU compiler/runtime stack. The Vitis AI EP has historically required
a model to be pre-quantized and compiled through that toolchain before
it can run on the NPU at all; a stock FP32 ONNX Model Zoo file like
`mobilenetv2-12.onnx` was never compiled for this target, so the EP
has nothing it can claim, silently and without complaint.

Getting further would mean installing AMD's separate Ryzen AI Software
SDK (its own multi-GB, proprietary quantizer and compiler) and
recompiling every benchmark model specifically for this NPU before it
could be benchmarked at all -- the same proportionality call as CUDA in
Day 6, but sharper here: even a successful install would make `quantize`
and `compare` fundamentally model-specific rather than "point this at
any ONNX model," which doesn't fit this tool's design. Not pursuing it
further, and not merging any of this session's Windows ML packages into
`npu-bench` itself -- the bootstrap/catalog flow is also a structurally
different code path (the entire session lifetime needs to live inside
the `initialize()` context manager) than the simple `providers=[name]`
list `_default_create_session` uses for every other candidate today,
and wiring in a path that still can't run an unmodified model wouldn't
earn its complexity.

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

# FP32 -> FP16 conversion for `npu-bench quantize`
pip install npu-bench[quantization]

# charts in `--output report.html` reports
pip install npu-bench[report]
```

## Usage

```bash
npu-bench devices               # list available compute devices and execution providers
npu-bench models list           # list the built-in model zoo
npu-bench models download NAME  # download and verify a model, caching it in ~/.npu-bench/models
npu-bench run --model NAME --device cpu --output run.md  # benchmark a zoo model or file path
npu-bench compare --model NAME            # benchmark on NPU, GPU, and CPU side by side
npu-bench sweep --model NAME --device cpu --batch-sizes 1,2,4,8,16,32  # find the best batch size
npu-bench quantize --model NAME --device cpu  # benchmark FP32 vs FP16 vs INT8
npu-bench compare --model NAME --output report.html  # also write a shareable report
npu-bench diff before.json after.json     # diff two saved JSON reports, e.g. before/after a driver update
```

The model zoo currently has six entries -- `mobilenetv2`, `resnet50`,
`mobilenetv2-int8`/`resnet50-int8` (the same two, statically quantized,
from the ONNX Model Zoo's own pre-validated files), `bert-tiny` (a
small BERT with random weights, useful for latency/throughput timing
even though its outputs aren't meaningful), and `whisper-tiny` (audio
encoder only). Every download is verified by SHA256 against a hash
recorded in `models.py`, checked against the actual published file --
not copied from documentation.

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

`compare` runs all three side by side and shows a failing device's
reason in the table instead of aborting the whole comparison. Memory
(process RSS, via `psutil`) and GPU power draw (via `nvidia-smi`,
NVIDIA-only) are included where available:

```
                                       npu-bench: bert-tiny -- NPU vs GPU vs CPU
+----------------------------------------------------------------------------------------------------------------------+
| Device | Provider                                    |    Mean |     p50 |     p95 | Throughput | Memory | GPU power |
|--------+---------------------------------------------+---------+---------+---------+------------+--------+-----------|
| NPU    | No execution provider for 'npu' actually    |       - |       - |       - |          - |      - |         - |
|        | activated. Tried:                           |         |         |         |            |        |           |
| GPU    | DmlExecutionProvider                        | 6.61 ms | 6.19 ms | 8.77 ms |    151.2/s | 272 MB |     5.0 W |
| CPU    | CPUExecutionProvider                        | 0.33 ms | 0.33 ms | 0.36 ms |   3072.8/s | 272 MB |         - |
+----------------------------------------------------------------------------------------------------------------------+
```

This table is rendered at a fixed, wider console width (120 columns)
rather than whatever the terminal auto-detects -- found by actually
running it: 8 columns of provider names and metrics truncated
`DmlExecutionProvider`/`CPUExecutionProvider` to unreadable fragments
like `DmlExe…` at rich's narrower default widths.

`sweep` finds the batch size with the best throughput for a given
model/device pair -- larger batches typically raise per-call latency
but improve throughput, up to the point where the device saturates:

```
 npu-bench: bert-tiny on CPU -- batch size
                   sweep
+-----------------------------------------+
| Batch | Mean latency |       Throughput |
|-------+--------------+-------------------|
|     1 |      0.31 ms |         3248.7/s |
|     2 |      0.42 ms |         4744.7/s |
|     4 |      0.79 ms |         5062.9/s |
|     8 |      0.78 ms |        10217.7/s |
|    16 |      0.84 ms | 19158.1/s (best) |
+-----------------------------------------+
```

The "(best)" marker is plain ASCII, not a Unicode arrow -- found by
actually running this on a legacy Windows console: an arrow glyph
crashed with `UnicodeEncodeError` under the `cp1252` codec rich fell
back to there.

A batch-size override only applies to axis 0 of an input when that
axis is genuinely dynamic in the model (verified: `mobilenetv2` and
`bert-tiny` both declare it as the symbolic name `"batch_size"`, not a
fixed int) -- a model exported with a fixed batch dimension keeps its
own value instead of being forced into a shape it never declared
support for. A batch size that fails aborts the whole sweep rather
than being silently skipped, unlike `compare`'s per-device tolerance:
reporting a worse batch size as the winner because a better one
quietly failed would defeat the point of sweeping at all.

### CUDA EP: investigated, not pursued

`onnxruntime-gpu` (the `CUDAExecutionProvider`) would be a second real
GPU path alongside DirectML on this machine's RTX 4070. Didn't pursue
it: the CUDA Toolkit and cuDNN aren't installed here (only the NVIDIA
display driver is -- no `cudart64_12.dll` on `PATH`, no `CUDA_PATH`
set), and onnxruntime only lists a provider in
`get_available_providers()` once it can actually load its runtime
libraries. Installing the full CUDA Toolkit just to exercise a second
GPU backend is a multi-GB, separate undertaking that doesn't add
NPU/GPU coverage DirectML doesn't already provide here -- not worth it
for this machine. A machine with CUDA already set up for other work
would likely get `CUDAExecutionProvider` for free from `onnxruntime-gpu`,
since it's one of `_PROVIDER_PRIORITY`'s candidates already.

### `quantize`: FP32 vs FP16 vs INT8

```
   npu-bench: mobilenetv2 on CPU -- FP32 vs FP16 vs INT8
+---------------------------------------------------------+
| Precision | Provider             |    Mean | Throughput |
|-----------+----------------------+---------+------------|
| FP32      | CPUExecutionProvider | 4.45 ms |    224.6/s |
| FP16      | CPUExecutionProvider | 9.62 ms |    103.9/s |
| INT8      | CPUExecutionProvider | 3.43 ms |    291.7/s |
+---------------------------------------------------------+
```

FP16 is genuinely *slower* than FP32 here -- a real finding, not a
bug: this CPU has no native FP16 acceleration, so FP16's actual
benefit shows up on GPU/NPU tensor cores, not CPU. `quantize` surfaces
that rather than hiding it. On a model without a registered INT8
variant (e.g. `bert-tiny`), or where FP16 conversion fails to produce
a loadable model (also `bert-tiny` -- see "Day 9" in CHANGELOG.md),
each shows its own error row instead of aborting the whole comparison.

### Reports: `--output report.md` / `.html` / `.json`

`run`, `compare`, `sweep`, and `quantize` all accept `--output PATH`, writing
a report alongside the usual terminal table -- Markdown, HTML, or
JSON, chosen by the file's extension. The terminal table is still
printed either way; `--output` is additive, not a replacement for it.
An HTML report embeds a throughput bar chart as a base64 PNG (needs
the `report` extra for matplotlib), so the whole thing stays one
self-contained file with no sibling image to lose track of when
sharing it. A JSON report is meant to be loaded back in (see `diff`
below), not read directly -- Markdown/HTML are the human-readable
formats.

```bash
npu-bench compare --model mobilenetv2 --output mobilenetv2-compare.html
# Report written to mobilenetv2-compare.html
```

An HTML report, rendered in a real browser (this machine's actual GPU/CPU
numbers for `mobilenetv2`, NPU row included to show how a failed device
is reported rather than silently omitted):

![Sample HTML report: a throughput bar chart above a table of per-device latency, throughput, memory, and GPU power](docs/assets/sample-report.png)

### `diff`: compare two saved JSON reports

Save a `--output *.json` report before changing something on the
machine -- a driver update, a new ONNX Runtime build, a BIOS setting --
and another after, then diff them label by label:

```bash
npu-bench compare --model mobilenetv2 --output before.json
# ... update the DirectML driver ...
npu-bench compare --model mobilenetv2 --output after.json
npu-bench diff before.json after.json
```

```
npu-bench diff: npu-bench: mobilenetv2 -- NPU vs GPU vs CPU -> npu-bench: mobilenetv2 -- NPU vs GPU vs CPU
+--------------------------------------------------------------------------------------------------+
| Label |                           Before |                             After | Throughput change |
|-------+----------------------------------+-----------------------------------+-------------------|
| NPU   |  No execution provider for 'npu' |   No execution provider for 'npu' |                 - |
|       |       actually activated. Tried: |        actually activated. Tried: |                   |
| GPU   |                4.22 ms (237.2/s) |                 2.60 ms (384.4/s) |            +62.0% |
| CPU   |                8.86 ms (112.8/s) |                 4.53 ms (220.9/s) |            +95.8% |
+--------------------------------------------------------------------------------------------------+
```

(The GPU/CPU improvement above is real output from this machine
across two separate runs -- just normal run-to-run variance, not an
actual driver change, since nothing on the machine changed between
them.) Only JSON round-trips -- Markdown/HTML are for people, not for
loading back in, so `diff` rejects them with a clear error. A label
present on only one side (e.g. an NPU execution provider that starts
working after a driver update and simply didn't exist in the "before"
report at all) shows as "(missing)" instead of failing the whole diff.
Diffing a device comparison against a batch-size sweep is rejected --
they're not the same shape, and row-by-row label matching between them
wouldn't mean anything.

`diff --max-regression PCT` turns the comparison into a pass/fail
check -- it exits non-zero (after printing the table) if any label's
throughput dropped by more than `PCT` percent, which is what makes
`diff` usable as a CI gate rather than only something a person reads:

```bash
npu-bench diff before.json after.json --max-regression 20
# Error: 'cpu' throughput dropped by 23.4% (limit: 20.0%).
```

A label missing from one side (or an `error` row on either side)
can't be compared, so it's never what triggers the failure -- the
check only ever fires on a label that actually ran on both sides and
got meaningfully slower.

### CI integration

[`examples/github-actions-benchmark-regression.yml`](examples/github-actions-benchmark-regression.yml)
is a GitHub Actions workflow that runs `compare` on every pull
request and fails it if throughput regresses more than 20% against a
baseline report committed to the repo (`benchmarks/baseline.json`,
refreshed by re-running the same `compare` command and committing the
result whenever it needs updating). It's deliberately not part of
this repo's own CI -- its workflow is specific to whatever model/
hardware a project wants to track, and shared CI runners are noisy
enough that a workflow gating on a precise threshold would be
flaky here. Copy it into your own project and adjust `--model` and
`--max-regression` for your case.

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

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full dev setup
(including the `onnxruntime`/`onnxruntime-directml` swap needed to
test DirectML-specific paths) and code style this project follows.
[docs/hardware-compatibility.md](docs/hardware-compatibility.md) has
the detailed version of the Supported hardware table above, including
what to include if you want to report results from hardware this
project hasn't seen yet.

## License

MIT
