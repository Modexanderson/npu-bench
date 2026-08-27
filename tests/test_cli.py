"""Tests for the CLI skeleton -- command wiring, not behavior (nothing
is implemented yet)."""

from __future__ import annotations

from click.testing import CliRunner

from npu_bench import __version__
from npu_bench.cli import main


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


class TestDevicesCommand:
    def test_exists_and_is_reachable(self) -> None:
        result = invoke("devices")
        assert result.exit_code != 0  # not implemented yet

    def test_help_text(self) -> None:
        result = invoke("devices", "--help")
        assert result.exit_code == 0
        assert "compute devices" in result.output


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
