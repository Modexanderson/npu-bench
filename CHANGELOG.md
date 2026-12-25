## Unreleased

- Project scaffold: CLI skeleton (`devices`, `run`), packaging, CI
- Hardware detection (`npu-bench devices`): enumerates CPU/GPU/NPU via
  Windows PnP device classes, cross-referenced against installed ONNX
  Runtime execution providers
- Model zoo (`npu-bench models list`/`download`): MobileNetV2, ResNet-50,
  and BERT-tiny, downloaded on demand and cached locally with SHA256
  verification. Whisper-tiny is registered but its checksum is not yet
  verified (see models.py)
- Benchmark runner (`npu-bench run`): loads a model on a chosen
  device, warms up, times individual inference runs, and reports
  mean/p50/p95/p99 latency and throughput. Input tensors are generated
  generically from each model's declared input shapes/dtypes, not
  hardcoded per model.
- **Known limitation, found by testing against real hardware:** DirectML's
  `device_filter="npu"` doesn't work with the standard
  `onnxruntime-directml` PyPI build (it isn't compiled with NPU
  adapter enumeration) -- `npu-bench run --device npu` fails with a
  clear error rather than silently benchmarking the CPU instead. See
  the README's "Why ONNX Runtime + DirectML" section. `--device gpu`
  and `--device cpu` both work end-to-end today.
- Provider auto-selection: when more than one execution provider could
  target a device, `npu-bench run` tries them in priority order
  (vendor NPU/GPU EP first, DirectML second, CPU last), verifying each
  one actually activates and falling through to the next on failure.
  Investigated the Vitis AI EP as an NPU path (Day 5): the current
  "Windows ML" distribution model requires the calling process to have
  MSIX package identity, which an unpackaged CLI doesn't have --
  documented in the README rather than worked around.
- `npu-bench compare`: benchmarks a model on NPU, GPU, and CPU side by
  side in one table. A device that fails shows its error in the table
  rather than aborting the whole comparison. Investigated
  `CUDAExecutionProvider` (`onnxruntime-gpu`) as a second GPU path on
  this machine's RTX 4070: not pursued, since the CUDA Toolkit/cuDNN
  aren't installed here (only the display driver), and setting that up
  is a multi-GB undertaking that wouldn't add device coverage DirectML
  doesn't already provide on this machine.
- Metrics collector: `run`/`compare` now report process memory (RSS,
  via `psutil`, a new base dependency) and GPU power draw (via
  `nvidia-smi`, NVIDIA-only -- no equivalent cross-vendor API exists at
  this level). Power is only measured for GPU benchmarks. Fixed a
  table-layout regression found by actually running `compare`: adding
  two more columns truncated provider names to unreadable fragments
  like "DmlExe…" at rich's default console width, so `compare`'s table
  now renders at a fixed, wider width instead.
