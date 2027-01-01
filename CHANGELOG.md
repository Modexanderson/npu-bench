## Unreleased

## 1.0.1 - 2027-01-01

- Fix: `npu-bench --version` reported `0.0.1` in the published 1.0.0
  wheel -- `__version__` was a hardcoded string in `__init__.py` that
  never got bumped alongside `pyproject.toml`'s version, while the
  package's own install metadata (what PyPI actually shows) was
  correct. Now reads the version from installed package metadata
  (`importlib.metadata.version`) so the two can't drift apart again.

## 1.0.0 - 2027-01-01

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
- `npu-bench sweep`: benchmarks a model at several batch sizes
  (default 1,2,4,8,16,32) and marks the one with the best throughput.
  `generate_dummy_inputs` now overrides axis 0 with the requested
  batch size, but only when that axis is genuinely dynamic in the
  model (verified: mobilenetv2/bert-tiny both declare it as the
  symbolic name "batch_size") -- a model with a fixed batch dimension
  keeps its own value rather than being forced into a shape it was
  never exported to accept. `throughput_ips` now scales by batch size,
  since N inferences completing per call is the actual point of
  batching. Unlike `compare`, a batch size that fails aborts the whole
  sweep instead of being silently skipped -- the two failure modes
  aren't equivalent (see runner.py). Found and fixed a real
  UnicodeEncodeError by actually running this on a legacy Windows
  console: a Unicode arrow marking the best batch size crashed under
  the cp1252 codec, replaced with plain ASCII.
- `npu-bench quantize`: benchmarks a model as FP32, FP16, and INT8 side
  by side. Added real, verified INT8 model-zoo entries
  (`mobilenetv2-int8`, `resnet50-int8`, both from the ONNX Model Zoo's
  own pre-quantized files) rather than attempting on-the-fly INT8
  quantization, which needs a representative calibration dataset to
  mean anything for static quantization. FP16 is converted on the fly
  via the new `quantization` extra (`onnx` + `onnxconverter-common`)
  and is genuinely best-effort -- verified directly, not assumed:
  `mobilenetv2` (a plain CNN) converts and loads cleanly, but
  `bert-tiny` (a transformer) produces a model ONNX Runtime refuses to
  load, with a type mismatch on a `Cast` node. Not every model has an
  INT8 entry either. Both gaps are reported as a clean per-row failure
  in the comparison table rather than crashing or being silently
  skipped -- the same tolerant philosophy as `compare`'s per-device
  handling, since "not every precision works for every architecture"
  is the expected norm here, not an anomaly. Also found, on real CPU
  hardware: FP16 is *slower* than FP32 on `CPUExecutionProvider` (no
  native FP16 CPU acceleration on this machine) -- FP16's real benefit
  shows up on GPU/NPU tensor cores, not CPU, which the comparison
  table surfaces rather than hides.
- Report generation: `compare`, `sweep`, and `quantize` all accept
  `--output PATH`, writing a self-contained Markdown or HTML report
  (chosen by extension) alongside the usual terminal table, so a
  benchmark run leaves behind something shareable instead of only a
  table that scrolls away. HTML reports embed a throughput chart as a
  base64 PNG (matplotlib, the `report` extra) so the file has no
  sibling image to lose track of; Markdown needs nothing beyond the
  standard library. Both comparison-shaped results (`compare`,
  `quantize`) and the sweep's batch-size list share one module
  (`report.py`) with renderers for each shape, since both already
  carry the same per-row "real result or a clean failure reason"
  distinction used throughout the rest of the comparison commands.
- CLI polish: `run` now also accepts `--output PATH`, matching
  `compare`/`sweep`/`quantize` -- it reuses the comparison report
  renderer with a single row rather than a separate code path, since a
  lone `run` result is the same shape as one row of `compare`'s.
  Checked CI-friendliness directly rather than assuming it: piping
  `run`'s output to a file (non-tty) confirmed rich already drops
  color codes on its own, and every failure path already raises a
  `click.ClickException` (clean message, non-zero exit, no traceback)
  rather than needing a separate "CI mode" flag.
- `npu-bench diff BEFORE AFTER`: diffs two saved JSON reports by
  throughput, label by label -- e.g. run `compare --output before.json`,
  update a driver, run `compare --output after.json` again, then `diff`
  the two to see what changed. Needed a machine-readable report format
  first, so `--output` now also accepts `.json` (alongside the existing
  `.md`/`.html`), serializing the same per-row data the other formats
  render, keyed by label (device, precision, or batch size) so it can
  be loaded back and matched up later. A label missing from either
  side (e.g. an NPU execution provider that didn't exist in the
  "before" report at all) shows as "(missing)" rather than failing the
  whole diff -- that is exactly the case this command exists for.
  Diffing two reports of different kinds (a device comparison against
  a batch-size sweep) is rejected with a clear error rather than
  producing a meaningless row-by-row match.
- `npu-bench diff --max-regression PCT`: turns `diff` into a CI gate,
  exiting non-zero (after printing the table) if any comparable
  label's throughput dropped by more than `PCT` percent. A label
  that's missing from one side, or errored on either side, is never
  what triggers the failure -- extracted the percentage-change
  calculation `diff`'s table cells already used into a standalone
  `throughput_pct_change` function so both the display and the gate
  check agree on what counts as a regression. Added
  `examples/github-actions-benchmark-regression.yml`, a GitHub Actions
  workflow showing the pattern end-to-end: benchmark on every PR, diff
  against a baseline report committed to the repo, fail the job past a
  threshold. Kept the baseline as a committed file rather than a
  GitHub Actions cache entry on purpose -- cache entries are immutable
  per key, so "update the baseline on every main push" fights the
  cache API rather than working with it.
- **Day 14, revisiting the NPU:** re-checked Day 5's "Windows ML needs
  MSIX package identity, not pursued" conclusion against current
  reality rather than assuming it still held, and it turned out to be
  wrong in a useful way. The missing piece was one more pip package,
  `wasdk-Microsoft.Windows.ApplicationModel.DynamicDependency.Bootstrap`
  -- its `initialize()` context manager gives an unpackaged `python.exe`
  the package identity `ExecutionProviderCatalog.get_default()` needs,
  no signed MSIX install required. With it, `find_all_providers()`
  lists real vendor EPs (including `VitisAIExecutionProvider` for this
  machine's AMD NPU), and `ensure_ready_async()` genuinely downloads
  and installs AMD's real NPU EP package via Windows ML. It still can't
  benchmark an unmodified model, though: `VitisAIExecutionProvider`
  claims zero nodes once a session actually runs, because (per the
  installed package's own DLLs) it needs a model pre-compiled through
  AMD's separate, proprietary Ryzen AI Software SDK first -- a stock
  ONNX Model Zoo file was never compiled for this target. No code
  changes from this -- documented the deeper finding in README, and
  deliberately didn't merge any of this session's Windows ML packages
  into `npu-bench` (same proportionality call as CUDA in Day 6, sharper
  here since even a working install would make benchmarking
  model-specific rather than "point this at any ONNX model").
- **Day 15, test gaps:** reviewed the existing suite (already thorough
  given TDD-as-you-go) for genuine coverage gaps rather than padding.
  Found and closed two: `throughput_pct_change`'s zero-baseline-
  throughput branch had no direct test, and the `diff` command's
  rendering of an errored row (vs. a merely missing one) was never
  exercised end-to-end. Also found and fixed a real CI-reliability
  issue along the way: two quantization tests passed a fresh `tmp_path`
  as `cache_dir`, which forced a real network download of the fp32
  model on every single test run instead of reusing the already-cached
  copy -- a source of both flakiness and ~2.5 extra minutes per full
  suite run. Fixed by seeding `tmp_path` with a copy of the real cached
  model instead of letting `get_model` hit the network; full suite
  dropped from ~204s to ~51s.
- **Day 16, README polish:** added CI/Python/license badges, a
  Quickstart section (three commands to a real result, before the
  full install/usage docs), and a "Supported hardware" table that
  distills the whole DirectML/Windows ML investigation into one
  at-a-glance status per vendor/device combination, with links to the
  relevant findings below. Also generated a real `compare --output
  report.html` report against this machine's actual hardware and
  screenshotted it (headless Chrome) into `docs/assets/sample-report.png`,
  embedded in the Reports section -- not a mockup.
- **Day 17, contributing + hardware docs:** added `CONTRIBUTING.md`
  (dev setup including the `onnxruntime`/`onnxruntime-directml` swap
  needed to test DirectML paths, code style this project actually
  follows, how to add a zoo model, PR expectations) and
  `docs/hardware-compatibility.md` (the detailed version of the
  README's Supported hardware table -- what's verified vs. inferred
  vs. untested, and what to include when reporting hardware this
  project hasn't seen). Added a matching GitHub issue template
  (`.github/ISSUE_TEMPLATE/hardware-report.md`) so reporting is a
  form, not a blank issue. README links to both.
