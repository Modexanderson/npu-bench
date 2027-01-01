# Contributing to npu-bench

Thanks for considering it. This project is small and the bar for a
first contribution is low -- fixing a typo, reporting hardware
results, or adding a test for something undertested are all welcome
alongside bigger changes.

## Development setup

```bash
git clone https://github.com/Modexanderson/npu-bench.git
cd npu-bench
pip install -e ".[dev]"
```

`dev` pulls in everything needed to work on the project: `onnxruntime`
(CPU), `onnx`/`onnxconverter-common` (for `quantize`'s FP16 path),
`matplotlib` (for HTML report charts), `pytest`, and `ruff`.

**One exception:** `onnxruntime` and `onnxruntime-directml` both
provide the same `onnxruntime` module and can't be installed
together (see the README's Installation section). `dev` installs
plain `onnxruntime`, so the full test suite runs CPU-only by default.
If you're working on anything DirectML-specific (`runner.py`'s GPU/NPU
paths, `devices.py`'s provider matching), swap it in:

```bash
pip install --force-reinstall --no-deps onnxruntime-directml
```

and swap back (`pip install --force-reinstall --no-deps onnxruntime`)
before running the full suite again, since `get_available_providers()`
reflects whichever one physically won the install.

## Running tests and lint

```bash
pytest
ruff check .
```

CI (`.github/workflows/ci.yml`) runs both across Python 3.10-3.13 on
every push and PR. A PR won't merge with either failing.

## Code style this project follows

- **Verify against real hardware/behavior before trusting
  documentation.** Several findings in the README (the DirectML
  `device_filter` limitation, the Windows ML package-identity fix,
  the Vitis AI EP's node-placement behavior) came from actually
  running things, not from reading vendor docs. If you're fixing a
  hardware-specific bug, the fix should be backed by something you
  ran, not just a plausible theory.
- **Tests are written alongside the code, not after.** Every module
  has a corresponding `tests/test_*.py` with real fixture data where
  feasible (see `test_devices.py`'s PowerShell JSON fixtures, captured
  from this project's own hardware) rather than loosely-shaped mocks.
- **No speculative abstraction.** If something's only needed once,
  write it inline. Three similar lines beat a premature helper.
- **Errors are reported per-row where failure is expected, raised
  where it isn't.** `compare_devices`/`compare_precisions` return a
  `BenchmarkError`/`QuantizationError` value for an unavailable device
  or an unsupported conversion -- that's an expected, common gap, not
  a bug. An unknown model name or a malformed batch size raises,
  since that's a caller mistake, not a hardware gap.

## Adding a model to the zoo

Models live in `src/npu_bench/models.py`'s `MODEL_ZOO` dict as a
`ModelSpec(name, url, filename, sha256, size_bytes, description)`.
The SHA256 and size must be computed from the actual published file
(not copied from a listing) -- `get_model` trusts a cached file by
size alone, and verifies the hash only right after a fresh download,
so a wrong recorded hash silently defeats that check on every future
run. Prefer a model already hosted somewhere stable (the ONNX Model
Zoo, a versioned release asset) over one that might move or be
regenerated.

## Reporting hardware compatibility

Running `npu-bench devices` (and ideally `compare`) on hardware this
project hasn't seen yet is one of the most useful contributions,
since the NPU story here is inherently per-vendor. See
[`docs/hardware-compatibility.md`](docs/hardware-compatibility.md)
for what to include and where it ends up.

## Pull requests

- Keep `CHANGELOG.md`'s `## Unreleased` section up to date with what
  your change adds or fixes -- a line or two is enough.
- If your change touches behavior the README documents (a command's
  output, a supported/unsupported device, an extra), update the
  relevant section in the same PR.
- Small, focused PRs are easier to review than one that bundles
  several unrelated changes.
