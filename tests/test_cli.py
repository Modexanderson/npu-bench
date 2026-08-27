"""Tests for the CLI. `devices` is real (backed by npu_bench.devices,
tested in test_devices.py -- these tests just check the CLI wires it
up correctly); `run` is still a stub."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from npu_bench import __version__
from npu_bench.cli import main
from npu_bench.devices import Device
from npu_bench.models import ChecksumMismatchError, ModelSpec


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
    def test_exists_and_is_reachable(self) -> None:
        result = invoke("run")
        assert result.exit_code != 0  # not implemented yet

    def test_defaults_device_to_npu(self) -> None:
        result = invoke("run")
        assert "device: 'npu'" in result.output

    def test_accepts_model_option(self) -> None:
        result = invoke("run", "--model", "mobilenet.onnx")
        assert "mobilenet.onnx" in result.output

    def test_accepts_device_option(self) -> None:
        result = invoke("run", "--device", "cpu")
        assert "device: 'cpu'" in result.output

    def test_help_text(self) -> None:
        result = invoke("run", "--help")
        assert result.exit_code == 0
        assert "--model" in result.output
        assert "--device" in result.output

    def test_help_documents_default_device(self) -> None:
        result = invoke("run", "--help")
        assert "npu" in result.output
