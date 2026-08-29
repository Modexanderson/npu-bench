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
