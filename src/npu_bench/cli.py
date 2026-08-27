"""Command-line interface for npu-bench."""

from __future__ import annotations

import click
from rich.console import Console
from rich.table import Table

from npu_bench import __version__
from npu_bench.devices import detect_devices
from npu_bench.models import ModelZooError, get_model, list_models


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
    found = detect_devices()

    table = Table(title="npu-bench: detected devices")
    table.add_column("Type", style="bold")
    table.add_column("Name")
    table.add_column("Vendor")
    table.add_column("Execution providers")

    type_order = {"npu": 0, "gpu": 1, "cpu": 2}
    for device in sorted(found, key=lambda d: type_order.get(d.device_type, 99)):
        providers = ", ".join(device.providers) if device.providers else "[dim]none available[/dim]"
        table.add_row(device.device_type.upper(), device.name, device.vendor or "-", providers)

    Console().print(table)

    if not any(d.device_type == "npu" for d in found):
        click.echo(
            "No NPU detected (or no matching execution provider installed -- "
            "see the README for onnxruntime-directml setup)."
        )


@main.group(no_args_is_help=True)
def models() -> None:
    """Manage the built-in model zoo (list, download)."""


@models.command("list")
def models_list() -> None:
    """List the models available in the built-in zoo."""
    table = Table(title="npu-bench: model zoo")
    table.add_column("Name", style="bold")
    table.add_column("Size")
    table.add_column("Description")

    for spec in sorted(list_models(), key=lambda s: s.name):
        size_mb = spec.size_bytes / (1024 * 1024)
        table.add_row(spec.name, f"{size_mb:.1f} MB", spec.description)

    Console().print(table)


@models.command("download")
@click.argument("name")
def models_download(name: str) -> None:
    """Download NAME (and verify its checksum) into the local cache."""
    try:
        path = get_model(name)
    except ModelZooError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{name}: {path}")


@main.command()
@click.option("--model", help="Path to an ONNX model, or a name from the built-in model zoo.")
@click.option(
    "--device", default="npu", show_default=True, help="Device to benchmark: npu, gpu, or cpu."
)
def run(model: str | None, device: str) -> None:
    """Run a benchmark and report latency/throughput."""
    click.echo(f"Benchmarking not yet implemented (model: {model!r}, device: {device!r})")
    raise SystemExit(1)
