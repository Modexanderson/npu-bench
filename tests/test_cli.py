"""Tests for the CLI wiring. The real logic behind each command
(device detection, model zoo, benchmark runner) has its own test
module -- these tests just check the CLI calls into it correctly and
renders/handles the result."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from npu_bench import __version__
from npu_bench.cli import main
from npu_bench.devices import Device
from npu_bench.models import ChecksumMismatchError, ModelSpec
from npu_bench.runner import BenchmarkError, BenchmarkResult


def invoke(*args: str):
    return CliRunner().invoke(main, list(args))


class TestMainGroup:
    def test_shows_help_with_no_args(self) -> None:
        result = invoke()
        # Click's own exit code for a bare no_args_is_help invocation
        # isn't stable across versions our >=8.1 constraint allows --
        # verified 0 on 8.1.x (what Python 3.9 resolves to) but 2 on
        # 8.5.0 (what 3.11+ resolves to). The thing that actually
        # matters -- that help text is shown at all -- is stable.
        assert "benchmark NPUs" in result.output

    def test_version_flag_reports_the_package_version(self) -> None:
        result = invoke("--version")
        assert result.exit_code == 0
        assert __version__ in result.output

    def test_version_flag_uses_the_prog_name(self) -> None:
        result = invoke("--version")
        assert "npu-bench" in result.output

    def test_unknown_command_fails(self) -> None:
        result = invoke("bogus")
        assert result.exit_code != 0

    def test_help_lists_devices_command(self) -> None:
        result = invoke("--help")
        assert "devices" in result.output

    def test_help_lists_run_command(self) -> None:
        result = invoke("--help")
        assert "run" in result.output

    def test_help_lists_models_command(self) -> None:
        result = invoke("--help")
        assert "models" in result.output

    def test_help_lists_sweep_command(self) -> None:
        result = invoke("--help")
        assert "sweep" in result.output

    def test_help_lists_quantize_command(self) -> None:
        result = invoke("--help")
        assert "quantize" in result.output

    def test_help_lists_diff_command(self) -> None:
        result = invoke("--help")
        assert "diff" in result.output


class TestDevicesCommand:
    def test_help_text(self) -> None:
        result = invoke("devices", "--help")
        assert result.exit_code == 0
        assert "compute devices" in result.output

    def test_lists_detected_devices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "npu_bench.cli.detect_devices",
            lambda: [
                Device(
                    name="Test NPU",
                    device_type="npu",
                    vendor="AMD",
                    providers=("DmlExecutionProvider",),
                ),
                Device(name="Test CPU", device_type="cpu", providers=("CPUExecutionProvider",)),
            ],
        )
        result = invoke("devices")
        assert result.exit_code == 0
        assert "Test NPU" in result.output
        assert "Test CPU" in result.output
        assert "DmlExecutionProvider" in result.output

    def test_flags_when_no_npu_is_detected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "npu_bench.cli.detect_devices",
            lambda: [
                Device(name="Test CPU", device_type="cpu", providers=("CPUExecutionProvider",))
            ],
        )
        result = invoke("devices")
        assert "No NPU detected" in result.output

    def test_says_nothing_about_missing_npu_when_one_is_present(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "npu_bench.cli.detect_devices",
            lambda: [
                Device(name="Test NPU", device_type="npu", providers=("DmlExecutionProvider",))
            ],
        )
        result = invoke("devices")
        assert "No NPU detected" not in result.output


class TestModelsCommand:
    def test_help_lists_list_and_download_subcommands(self) -> None:
        result = invoke("models", "--help")
        assert result.exit_code == 0
        assert "list" in result.output
        assert "download" in result.output

    def test_list_shows_registered_models(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "npu_bench.cli.list_models",
            lambda: [
                ModelSpec(
                    name="mobilenetv2",
                    url="https://example.com/m.onnx",
                    filename="m.onnx",
                    sha256="abc",
                    size_bytes=1024 * 1024,
                    description="A test model",
                )
            ],
        )
        result = invoke("models", "list")
        assert result.exit_code == 0
        assert "mobilenetv2" in result.output
        assert "A test model" in result.output

    def test_download_reports_the_cached_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("npu_bench.cli.get_model", lambda name: f"/cache/{name}.onnx")
        result = invoke("models", "download", "mobilenetv2")
        assert result.exit_code == 0
        assert "/cache/mobilenetv2.onnx" in result.output

    def test_download_reports_zoo_errors_as_a_clean_cli_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def raise_checksum_error(name: str):
            raise ChecksumMismatchError(f"{name}: checksum mismatch")

        monkeypatch.setattr("npu_bench.cli.get_model", raise_checksum_error)
        result = invoke("models", "download", "mobilenetv2")
        assert result.exit_code != 0
        assert "checksum mismatch" in result.output
        # A clean CLI error, not a raw traceback.
        assert "Traceback" not in result.output


class TestRunCommand:
    def _mock_benchmark(self, monkeypatch: pytest.MonkeyPatch, **overrides) -> None:
        defaults = dict(
            model="resolved-model.onnx",
            device="npu",
            provider="DmlExecutionProvider",
            warmup_runs=5,
            latencies_ms=(1.0, 2.0, 3.0),
        )
        defaults.update(overrides)
        monkeypatch.setattr("npu_bench.cli._resolve_model", lambda model: defaults["model"])
        monkeypatch.setattr(
            "npu_bench.cli.run_benchmark", lambda *a, **k: BenchmarkResult(**defaults)
        )

    def test_requires_the_model_option(self) -> None:
        result = invoke("run")
        assert result.exit_code != 0
        assert "--model" in result.output

    def test_reports_results_for_a_successful_benchmark(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._mock_benchmark(monkeypatch)
        result = invoke("run", "--model", "mobilenetv2")
        assert result.exit_code == 0
        assert "DmlExecutionProvider" in result.output
        assert "NPU" in result.output

    def test_passes_device_through(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured = {}

        def fake_run_benchmark(model_path, device, **kwargs):
            captured["device"] = device
            return BenchmarkResult(
                model=model_path,
                device=device,
                provider="CPUExecutionProvider",
                warmup_runs=5,
                latencies_ms=(1.0,),
            )

        monkeypatch.setattr("npu_bench.cli._resolve_model", lambda model: model)
        monkeypatch.setattr("npu_bench.cli.run_benchmark", fake_run_benchmark)

        invoke("run", "--model", "m.onnx", "--device", "cpu")

        assert captured["device"] == "cpu"

    def test_rejects_an_unknown_device_choice(self) -> None:
        result = invoke("run", "--model", "m.onnx", "--device", "tpu")
        assert result.exit_code != 0

    def test_passes_warmup_and_iterations_through(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured = {}

        def fake_run_benchmark(model_path, device, *, warmup, iterations):
            captured["warmup"] = warmup
            captured["iterations"] = iterations
            return BenchmarkResult(
                model=model_path,
                device=device,
                provider="CPUExecutionProvider",
                warmup_runs=warmup,
                latencies_ms=(1.0,),
            )

        monkeypatch.setattr("npu_bench.cli._resolve_model", lambda model: model)
        monkeypatch.setattr("npu_bench.cli.run_benchmark", fake_run_benchmark)

        invoke("run", "--model", "m.onnx", "--warmup", "2", "--iterations", "7")

        assert captured == {"warmup": 2, "iterations": 7}

    def test_reports_a_benchmark_error_as_a_clean_cli_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def raise_benchmark_error(*a, **k):
            raise BenchmarkError("No npu device detected on this machine.")

        monkeypatch.setattr("npu_bench.cli._resolve_model", lambda model: model)
        monkeypatch.setattr("npu_bench.cli.run_benchmark", raise_benchmark_error)

        result = invoke("run", "--model", "m.onnx")

        assert result.exit_code != 0
        assert "No npu device detected" in result.output
        assert "Traceback" not in result.output

    def test_unresolvable_model_is_a_clean_cli_error(self) -> None:
        result = invoke("run", "--model", "not-a-zoo-name-or-a-real-path.onnx")
        assert result.exit_code != 0
        assert "Traceback" not in result.output

    def test_help_text(self) -> None:
        result = invoke("run", "--help")
        assert result.exit_code == 0
        assert "--model" in result.output
        assert "--device" in result.output
        assert "--output" in result.output

    def test_help_documents_default_device(self) -> None:
        result = invoke("run", "--help")
        assert "npu" in result.output

    def test_output_writes_a_report_and_still_prints_the_table(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._mock_benchmark(monkeypatch)
        report_path = tmp_path / "run.md"

        result = invoke("run", "--model", "mobilenetv2", "--output", str(report_path))

        assert result.exit_code == 0
        assert "DmlExecutionProvider" in result.output  # table still printed
        assert f"Report written to {report_path}" in result.output
        assert report_path.read_text(encoding="utf-8").startswith("# npu-bench:")

    def test_output_rejects_an_unknown_extension(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._mock_benchmark(monkeypatch)

        result = invoke(
            "run", "--model", "mobilenetv2", "--output", str(tmp_path / "report.pdf")
        )

        assert result.exit_code != 0
        assert ".pdf" in result.output


class TestCompareCommand:
    def test_requires_the_model_option(self) -> None:
        result = invoke("compare")
        assert result.exit_code != 0
        assert "--model" in result.output

    def test_shows_a_row_per_device_type(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("npu_bench.cli._resolve_model", lambda model: "resolved.onnx")
        monkeypatch.setattr(
            "npu_bench.cli.compare_devices",
            lambda *a, **k: {
                "npu": BenchmarkError("VitisAIExecutionProvider: not installed"),
                "gpu": BenchmarkResult(
                    model="resolved.onnx",
                    device="gpu",
                    provider="DmlExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(5.0, 6.0),
                ),
                "cpu": BenchmarkResult(
                    model="resolved.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(1.0, 2.0),
                ),
            },
        )

        result = invoke("compare", "--model", "bert-tiny")

        assert result.exit_code == 0
        assert "NPU" in result.output
        assert "not installed" in result.output
        assert "DmlExecutionProvider" in result.output
        assert "CPUExecutionProvider" in result.output

    def test_help_text(self) -> None:
        result = invoke("compare", "--help")
        assert result.exit_code == 0
        assert "--model" in result.output
        assert "NPU" in result.output
        assert "--output" in result.output

    def test_truncates_a_multiline_error_to_its_first_line(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("npu_bench.cli._resolve_model", lambda model: "resolved.onnx")
        multiline_error = BenchmarkError(
            "No execution provider for 'npu' actually activated. Tried:\n"
            "  - DmlExecutionProvider: some very long multi-line explanation\n"
            "    that would otherwise wreck the table layout"
        )
        monkeypatch.setattr(
            "npu_bench.cli.compare_devices",
            lambda *a, **k: {
                "npu": multiline_error,
                "gpu": BenchmarkResult(
                    model="resolved.onnx",
                    device="gpu",
                    provider="DmlExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(5.0,),
                ),
                "cpu": BenchmarkResult(
                    model="resolved.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(1.0,),
                ),
            },
        )

        result = invoke("compare", "--model", "bert-tiny")

        # rich wraps long cell text to the column width, so check for
        # a short fragment guaranteed not to be split by that wrap
        # rather than the whole first line verbatim.
        assert "Tried:" in result.output
        assert "wreck the table layout" not in result.output

    def _mock_compare_all_devices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("npu_bench.cli._resolve_model", lambda model: "resolved.onnx")
        monkeypatch.setattr(
            "npu_bench.cli.compare_devices",
            lambda *a, **k: {
                "npu": BenchmarkError("not installed"),
                "gpu": BenchmarkResult(
                    model="resolved.onnx",
                    device="gpu",
                    provider="DmlExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(5.0,),
                ),
                "cpu": BenchmarkResult(
                    model="resolved.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(1.0,),
                ),
            },
        )

    def test_output_writes_a_report_and_still_prints_the_table(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._mock_compare_all_devices(monkeypatch)
        report_path = tmp_path / "report.md"

        result = invoke("compare", "--model", "bert-tiny", "--output", str(report_path))

        assert result.exit_code == 0
        assert "CPUExecutionProvider" in result.output  # table still printed
        assert f"Report written to {report_path}" in result.output
        assert report_path.read_text(encoding="utf-8").startswith("# npu-bench:")

    def test_output_rejects_an_unknown_extension(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._mock_compare_all_devices(monkeypatch)

        result = invoke(
            "compare", "--model", "bert-tiny", "--output", str(tmp_path / "report.pdf")
        )

        assert result.exit_code != 0
        assert ".pdf" in result.output


class TestSweepCommand:
    def _mock_sweep(self, monkeypatch: pytest.MonkeyPatch, results: list[BenchmarkResult]) -> list:
        monkeypatch.setattr("npu_bench.cli._resolve_model", lambda model: "resolved.onnx")
        calls = []
        monkeypatch.setattr(
            "npu_bench.cli.sweep_batch_sizes",
            lambda *a, **k: (calls.append((a, k)), results)[1],
        )
        return calls

    def test_requires_the_model_option(self) -> None:
        result = invoke("sweep")
        assert result.exit_code != 0
        assert "--model" in result.output

    def test_help_text(self) -> None:
        result = invoke("sweep", "--help")
        assert result.exit_code == 0
        assert "--model" in result.output
        assert "--batch-sizes" in result.output
        assert "--output" in result.output

    def test_shows_a_row_per_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._mock_sweep(
            monkeypatch,
            [
                BenchmarkResult(
                    model="resolved.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(10.0,),
                    batch_size=1,
                ),
                BenchmarkResult(
                    model="resolved.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(15.0,),
                    batch_size=4,
                ),
            ],
        )

        result = invoke("sweep", "--model", "bert-tiny")

        assert result.exit_code == 0
        assert "1" in result.output
        assert "4" in result.output

    def test_marks_the_highest_throughput_batch_size_as_best(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._mock_sweep(
            monkeypatch,
            [
                # batch=1 at 10ms -> 100/s; batch=4 at 15ms -> 266.7/s
                # (higher throughput despite higher latency) -- the
                # winner should be picked by throughput, not latency.
                BenchmarkResult(
                    model="resolved.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(10.0,),
                    batch_size=1,
                ),
                BenchmarkResult(
                    model="resolved.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(15.0,),
                    batch_size=4,
                ),
            ],
        )

        result = invoke("sweep", "--model", "bert-tiny")

        lines = result.output.splitlines()
        best_line = next(line for line in lines if "best" in line)
        assert "266.7" in best_line

    def test_parses_comma_separated_batch_sizes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = self._mock_sweep(
            monkeypatch,
            [
                BenchmarkResult(
                    model="resolved.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(1.0,),
                    batch_size=1,
                )
            ],
        )

        invoke("sweep", "--model", "bert-tiny", "--batch-sizes", "1,3,9")

        args, kwargs = calls[0]
        assert args[2] == (1, 3, 9)

    def test_rejects_a_non_integer_batch_size(self) -> None:
        result = invoke("sweep", "--model", "bert-tiny", "--batch-sizes", "1,x,3")
        assert result.exit_code != 0

    def test_rejects_a_batch_size_below_one(self) -> None:
        result = invoke("sweep", "--model", "bert-tiny", "--batch-sizes", "0,2")
        assert result.exit_code != 0

    def test_defaults_device_to_cpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = self._mock_sweep(
            monkeypatch,
            [
                BenchmarkResult(
                    model="resolved.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(1.0,),
                    batch_size=1,
                )
            ],
        )

        invoke("sweep", "--model", "bert-tiny")

        args, kwargs = calls[0]
        assert args[1] == "cpu"

    def test_output_writes_a_report(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self._mock_sweep(
            monkeypatch,
            [
                BenchmarkResult(
                    model="resolved.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(1.0,),
                    batch_size=1,
                )
            ],
        )
        report_path = tmp_path / "sweep.html"

        result = invoke("sweep", "--model", "bert-tiny", "--output", str(report_path))

        assert result.exit_code == 0
        assert f"Report written to {report_path}" in result.output
        assert report_path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


class TestQuantizeCommand:
    def test_requires_the_model_option(self) -> None:
        result = invoke("quantize")
        assert result.exit_code != 0
        assert "--model" in result.output

    def test_rejects_a_non_zoo_model_path(self) -> None:
        result = invoke("quantize", "--model", "./some/local/file.onnx")
        assert result.exit_code != 0
        assert "isn't a zoo model" in result.output

    def test_help_text(self) -> None:
        result = invoke("quantize", "--help")
        assert result.exit_code == 0
        assert "--model" in result.output
        assert "FP32" in result.output
        assert "--output" in result.output

    def test_shows_a_row_per_precision(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from npu_bench.runner import BenchmarkError as RunnerBenchmarkError

        monkeypatch.setattr(
            "npu_bench.cli.compare_precisions",
            lambda *a, **k: {
                "fp32": BenchmarkResult(
                    model="m.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(10.0,),
                ),
                "fp16": RunnerBenchmarkError("FP16 conversion produced a model that can't load"),
                "int8": BenchmarkResult(
                    model="m-int8.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(5.0,),
                ),
            },
        )

        result = invoke("quantize", "--model", "mobilenetv2")

        assert result.exit_code == 0
        assert "FP32" in result.output
        assert "FP16" in result.output
        assert "INT8" in result.output
        assert "can't load" in result.output

    def test_output_writes_a_report(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        from npu_bench.runner import BenchmarkError as RunnerBenchmarkError

        monkeypatch.setattr(
            "npu_bench.cli.compare_precisions",
            lambda *a, **k: {
                "fp32": BenchmarkResult(
                    model="m.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(10.0,),
                ),
                "fp16": RunnerBenchmarkError("FP16 conversion produced a model that can't load"),
                "int8": BenchmarkResult(
                    model="m-int8.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(5.0,),
                ),
            },
        )
        report_path = tmp_path / "quantize.md"

        result = invoke(
            "quantize", "--model", "mobilenetv2", "--output", str(report_path)
        )

        assert result.exit_code == 0
        assert f"Report written to {report_path}" in result.output
        assert report_path.read_text(encoding="utf-8").startswith("# npu-bench:")


class TestDiffCommand:
    def _write_report(self, path: Path, rows: dict, *, title: str = "t") -> None:
        from npu_bench.report import write_comparison_report

        results = {
            label: (
                row
                if isinstance(row, BenchmarkError)
                else BenchmarkResult(
                    model="m.onnx",
                    device=label,
                    provider=row.get("provider", "CPUExecutionProvider"),
                    warmup_runs=5,
                    latencies_ms=row.get("latencies_ms", (10.0,)),
                )
            )
            for label, row in rows.items()
        }
        write_comparison_report(path, results, title=title)

    def test_requires_two_arguments(self, tmp_path: Path) -> None:
        self._write_report(tmp_path / "before.json", {"cpu": {}})
        result = invoke("diff", str(tmp_path / "before.json"))
        assert result.exit_code != 0

    def test_shows_a_row_per_label_with_a_throughput_change(self, tmp_path: Path) -> None:
        self._write_report(
            tmp_path / "before.json", {"cpu": {"latencies_ms": (10.0,)}}, title="before run"
        )
        self._write_report(
            tmp_path / "after.json", {"cpu": {"latencies_ms": (5.0,)}}, title="after run"
        )

        result = invoke("diff", str(tmp_path / "before.json"), str(tmp_path / "after.json"))

        assert result.exit_code == 0
        assert "CPU" in result.output
        assert "before run" in result.output
        assert "after run" in result.output
        # mean halved -> throughput doubled -> +100% change
        assert "+100.0%" in result.output

    def test_shows_missing_for_a_label_only_in_after(self, tmp_path: Path) -> None:
        self._write_report(tmp_path / "before.json", {"cpu": {}})
        self._write_report(tmp_path / "after.json", {"cpu": {}, "npu": {}})

        result = invoke("diff", str(tmp_path / "before.json"), str(tmp_path / "after.json"))

        assert result.exit_code == 0
        assert "NPU" in result.output
        assert "missing" in result.output

    def test_shows_an_error_row_and_no_throughput_change_when_a_side_errored(
        self, tmp_path: Path
    ) -> None:
        self._write_report(
            tmp_path / "before.json", {"npu": BenchmarkError("no NPU provider available")}
        )
        self._write_report(tmp_path / "after.json", {"npu": {}})

        result = invoke("diff", str(tmp_path / "before.json"), str(tmp_path / "after.json"))

        assert result.exit_code == 0
        assert "no NPU provider available" in result.output

    def test_rejects_a_markdown_report_since_only_json_round_trips(
        self, tmp_path: Path
    ) -> None:
        from npu_bench.report import write_comparison_report

        md_path = tmp_path / "before.md"
        write_comparison_report(
            md_path,
            {
                "cpu": BenchmarkResult(
                    model="m.onnx",
                    device="cpu",
                    provider="CPUExecutionProvider",
                    warmup_runs=5,
                    latencies_ms=(1.0,),
                )
            },
            title="t",
        )
        self._write_report(tmp_path / "after.json", {"cpu": {}})

        result = invoke("diff", str(md_path), str(tmp_path / "after.json"))

        assert result.exit_code != 0
        assert "as a JSON report" in result.output

    def test_rejects_valid_json_that_isnt_a_report(self, tmp_path: Path) -> None:
        import json

        not_a_report = tmp_path / "before.json"
        not_a_report.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
        self._write_report(tmp_path / "after.json", {"cpu": {}})

        result = invoke("diff", str(not_a_report), str(tmp_path / "after.json"))

        assert result.exit_code != 0
        assert "doesn't look like a report" in result.output

    def test_rejects_a_missing_file(self, tmp_path: Path) -> None:
        self._write_report(tmp_path / "after.json", {"cpu": {}})
        result = invoke("diff", str(tmp_path / "does-not-exist.json"), str(tmp_path / "after.json"))
        assert result.exit_code != 0

    def test_help_text(self) -> None:
        result = invoke("diff", "--help")
        assert result.exit_code == 0
        assert "driver update" in result.output
        assert "--max-regression" in result.output

    def test_max_regression_fails_the_build_on_a_real_regression(self, tmp_path: Path) -> None:
        # mean doubled -> throughput halved -> -50% change
        self._write_report(tmp_path / "before.json", {"cpu": {"latencies_ms": (5.0,)}})
        self._write_report(tmp_path / "after.json", {"cpu": {"latencies_ms": (10.0,)}})

        result = invoke(
            "diff",
            str(tmp_path / "before.json"),
            str(tmp_path / "after.json"),
            "--max-regression",
            "10",
        )

        assert result.exit_code != 0
        assert "dropped by 50.0%" in result.output

    def test_max_regression_passes_within_the_limit(self, tmp_path: Path) -> None:
        # mean goes from 10ms to 10.5ms -> throughput drops ~4.8%
        self._write_report(tmp_path / "before.json", {"cpu": {"latencies_ms": (10.0,)}})
        self._write_report(tmp_path / "after.json", {"cpu": {"latencies_ms": (10.5,)}})

        result = invoke(
            "diff",
            str(tmp_path / "before.json"),
            str(tmp_path / "after.json"),
            "--max-regression",
            "10",
        )

        assert result.exit_code == 0

    def test_without_max_regression_a_regression_does_not_fail_the_build(
        self, tmp_path: Path
    ) -> None:
        self._write_report(tmp_path / "before.json", {"cpu": {"latencies_ms": (5.0,)}})
        self._write_report(tmp_path / "after.json", {"cpu": {"latencies_ms": (10.0,)}})

        result = invoke("diff", str(tmp_path / "before.json"), str(tmp_path / "after.json"))

        assert result.exit_code == 0

    def test_max_regression_ignores_a_label_missing_from_either_side(
        self, tmp_path: Path
    ) -> None:
        self._write_report(tmp_path / "before.json", {"cpu": {"latencies_ms": (5.0,)}})
        self._write_report(
            tmp_path / "after.json", {"cpu": {"latencies_ms": (5.0,)}, "npu": {}}
        )

        result = invoke(
            "diff",
            str(tmp_path / "before.json"),
            str(tmp_path / "after.json"),
            "--max-regression",
            "10",
        )

        assert result.exit_code == 0
