## Unreleased

- Project scaffold: CLI skeleton (`devices`, `run`), packaging, CI
- Hardware detection (`npu-bench devices`): enumerates CPU/GPU/NPU via
  Windows PnP device classes, cross-referenced against installed ONNX
  Runtime execution providers
- Model zoo (`npu-bench models list`/`download`): MobileNetV2, ResNet-50,
  and BERT-tiny, downloaded on demand and cached locally with SHA256
  verification. Whisper-tiny is registered but its checksum is not yet
  verified (see models.py)
