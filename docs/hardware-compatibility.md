# Hardware compatibility

This is the detailed version of the README's "Supported hardware"
table -- what's actually been verified, on what, and why the gaps are
gaps. The NPU landscape on Windows is inherently per-vendor and
moving (see the README's "Why ONNX Runtime + DirectML" and Day 5/14
sections for the full investigation), so this file exists to track
it as it changes rather than going stale inside a single table cell.

## How `npu-bench` picks a provider

When more than one execution provider could serve a requested device
type, `runner.py` tries candidates in this order, verifying each one
actually activates (via `session.get_providers()` after creation, not
just "accepted without error") rather than assuming the first one
that doesn't raise is the one that ran:

1. A vendor-specific EP, if actually installed and working:
   `VitisAIExecutionProvider` (AMD), `CUDAExecutionProvider` /
   `ROCMExecutionProvider` (NVIDIA / AMD GPU, not currently a base
   extra -- see "CUDA EP: investigated, not pursued" in the README)
2. `DmlExecutionProvider` (DirectML) -- works for GPU, not for NPU on
   the standard PyPI build (see below)
3. `CPUExecutionProvider` -- always available, always last

A device type with no working candidate fails with a specific error
naming every provider tried and why, rather than silently falling
back to CPU and reporting a misleading result.

## Verified configurations

Only one machine has been verified end-to-end so far -- this
project's own dev hardware. Everything else in the table below is
either inferred from how the code path works (DirectML's `gpu` filter
is vendor-agnostic in principle) or explicitly untested. If you run
`npu-bench` on hardware not listed here, see "Reporting your
hardware" below -- that's the single most useful non-code
contribution to this project right now.

| Vendor | Device | Provider | Status | Verified on |
|---|---|---|---|---|
| AMD | CPU (Ryzen AI 9 HX 370) | `CPUExecutionProvider` | ✅ Works | This project's dev machine |
| NVIDIA | GPU (RTX 4070 Laptop) | `DmlExecutionProvider` | ✅ Works | This project's dev machine |
| AMD | GPU/iGPU (Radeon 890M) | `DmlExecutionProvider` | ✅ Works | This project's dev machine |
| AMD | NPU (XDNA, via Ryzen AI 9 HX 370) | `DmlExecutionProvider` with `device_filter="npu"` | ❌ Rejected by the standard `onnxruntime-directml` PyPI build (`Invalid Filter provided for DirectML EP device selection`) | This project's dev machine, `onnxruntime-directml` 1.24.4 |
| AMD | NPU (XDNA) | `VitisAIExecutionProvider` via classic wheel (`pip install onnxruntime_vitisai`) | ❓ Untested here -- this machine only has the Windows ML-managed EP, not the classic wheel | -- |
| AMD | NPU (XDNA) | `VitisAIExecutionProvider` via Windows ML (`ExecutionProviderCatalog`) | ⚠️ Installs and registers successfully, but claims zero nodes at session creation -- needs a model pre-compiled through AMD's separate Ryzen AI Software SDK first, which `npu-bench` doesn't integrate (see README Day 14) | This project's dev machine |
| Intel | NPU | `DmlExecutionProvider` | ❓ Untested. Likely hits the same `device_filter` rejection as AMD, since that's a limitation of the PyPI `onnxruntime-directml` build itself, not AMD-specific | -- |
| Qualcomm | NPU | `DmlExecutionProvider` | ❓ Untested | -- |
| Intel / Qualcomm | GPU | `DmlExecutionProvider` | ❓ Untested, but same code path as the verified NVIDIA/AMD GPU rows above, so likely works | -- |

## Reporting your hardware

If you've run `npu-bench` on hardware not in the table above (or can
confirm/deny one of the "untested" rows), please open an issue with:

1. The output of `npu-bench devices`.
2. The output of `npu-bench compare --model mobilenetv2 --output report.json`,
   plus the contents of `report.json` (or just paste the printed
   table -- the JSON is only needed if you also want it usable with
   `npu-bench diff` later).
3. Which `npu-bench` extra you installed (`cpu`, `directml`, etc.) and
   its resolved version (`pip show onnxruntime-directml` or
   equivalent).
4. Anything that didn't match what's documented here -- that's
   usually the most useful part of the report.

A report that contradicts a "✅ Works" row (i.e. it *doesn't* work on
your hardware) is just as useful as one confirming a "❓ Untested" row
-- both narrow down what's actually vendor/driver-specific versus
what's a PyPI package limitation across the board.
