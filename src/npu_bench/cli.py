"""Command-line interface for npu-bench."""

from __future__ import annotations

import click

from npu_bench import __version__


@click.group(no_args_is_help=True)
@click.version_option(__version__, prog_name="npu-bench")
def main() -> None:
    """npu-bench - benchmark NPUs and other on-device AI accelerators.

    Runs standard ONNX models across whatever execution providers are
    available on this machine (NPU, GPU, CPU) via ONNX Runtime, and
    reports latency, throughput, and memory side by side.
    """


@main.command()
def devices() -> None:
    """List the compute devices and execution providers available here."""
    click.echo("Device detection not yet implemented")
    raise SystemExit(1)


@main.command()
@click.option("--model", help="Path to an ONNX model, or a name from the built-in model zoo.")
@click.option(
    "--device", default="npu", show_default=True, help="Device to benchmark: npu, gpu, or cpu."
)
def run(model: str | None, device: str) -> None:
    """Run a benchmark and report latency/throughput."""
    click.echo(f"Benchmarking not yet implemented (model: {model!r}, device: {device!r})")
    raise SystemExit(1)
