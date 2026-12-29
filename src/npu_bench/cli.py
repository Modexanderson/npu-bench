"""Command-line interface for npu-bench."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from npu_bench import __version__
from npu_bench.devices import detect_devices
from npu_bench.models import MODEL_ZOO, ModelZooError, get_model, list_models
from npu_bench.quantization import QuantizationError, compare_precisions
from npu_bench.report import (
    DiffRow,
    ReportError,
    diff_reports,
    load_report,
    throughput_pct_change,
    write_comparison_report,
    write_sweep_report,
)
from npu_bench.runner import BenchmarkError, compare_devices, run_benchmark, sweep_batch_sizes

_OUTPUT_OPTION = click.option(
    "--output",
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
    help="Also write a report here. Format is chosen by extension (.md/.html/.json).",
)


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


def _resolve_model(model: str) -> str:
    """Resolves MODEL to a local file path -- either a zoo name
    (downloaded/cached first) or a path that already exists."""
    if model in MODEL_ZOO:
        return str(get_model(model))
    if not Path(model).exists():
        raise click.ClickException(
            f"{model!r} isn't a zoo model ({', '.join(sorted(MODEL_ZOO))}) or an existing file."
        )
    return model


@main.command()
@click.option(
    "--model",
    required=True,
    help="Path to an ONNX model, or a name from the built-in model zoo.",
)
@click.option(
    "--device",
    type=click.Choice(["npu", "gpu", "cpu"]),
    default="npu",
    show_default=True,
    help="Device to benchmark.",
)
@click.option("--warmup", default=5, show_default=True, help="Untimed warmup runs.")
@click.option("--iterations", default=20, show_default=True, help="Timed runs to measure.")
@_OUTPUT_OPTION
def run(model: str, device: str, warmup: int, iterations: int, output: Path | None) -> None:
    """Run a benchmark and report latency/throughput."""
    model_path = _resolve_model(model)

    try:
        result = run_benchmark(model_path, device, warmup=warmup, iterations=iterations)
    except (BenchmarkError, ModelZooError) as error:
        raise click.ClickException(str(error)) from error

    title = f"npu-bench: {model} on {result.provider}"
    if output is not None:
        # Reuses the comparison report shape with a single row -- a
        # lone `run` result is the same kind of data `compare` puts in
        # each row, just without the other devices.
        try:
            write_comparison_report(output, {device: result}, title=title)
        except ReportError as error:
            raise click.ClickException(str(error)) from error
        click.echo(f"Report written to {output}")

    table = Table(title=title)
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Device", result.device.upper())
    table.add_row("Warmup runs", str(result.warmup_runs))
    table.add_row("Timed runs", str(result.timed_runs))
    table.add_row("Mean latency", f"{result.mean_ms:.2f} ms")
    table.add_row("p50 latency", f"{result.p50_ms:.2f} ms")
    table.add_row("p95 latency", f"{result.p95_ms:.2f} ms")
    table.add_row("p99 latency", f"{result.p99_ms:.2f} ms")
    table.add_row("Min / Max", f"{result.min_ms:.2f} / {result.max_ms:.2f} ms")
    table.add_row("Throughput", f"{result.throughput_ips:.1f} inferences/sec")
    if result.peak_memory_mb is not None:
        table.add_row("Process memory", f"{result.peak_memory_mb:.1f} MB")
    if result.power_draw_w is not None:
        table.add_row("GPU power draw", f"{result.power_draw_w:.1f} W")

    Console().print(table)


@main.command()
@click.option(
    "--model",
    required=True,
    help="Path to an ONNX model, or a name from the built-in model zoo.",
)
@click.option("--warmup", default=5, show_default=True, help="Untimed warmup runs.")
@click.option("--iterations", default=20, show_default=True, help="Timed runs to measure.")
@_OUTPUT_OPTION
def compare(model: str, warmup: int, iterations: int, output: Path | None) -> None:
    """Benchmark MODEL on NPU, GPU, and CPU side by side.

    A device that doesn't have a working execution provider shows its
    failure reason in the table rather than stopping the comparison --
    most machines don't have a working NPU path today (see the
    README), and that shouldn't block comparing GPU against CPU.
    """
    model_path = _resolve_model(model)

    try:
        results = compare_devices(model_path, warmup=warmup, iterations=iterations)
    except ModelZooError as error:
        raise click.ClickException(str(error)) from error

    title = f"npu-bench: {model} -- NPU vs GPU vs CPU"
    if output is not None:
        try:
            write_comparison_report(output, results, title=title)
        except ReportError as error:
            raise click.ClickException(str(error)) from error
        click.echo(f"Report written to {output}")

    table = Table(title=title)
    table.add_column("Device", style="bold")
    table.add_column("Provider")
    table.add_column("Mean", justify="right")
    table.add_column("p50", justify="right")
    table.add_column("p95", justify="right")
    table.add_column("Throughput", justify="right")
    table.add_column("Memory", justify="right")
    table.add_column("GPU power", justify="right")

    for device_type in ("npu", "gpu", "cpu"):
        result = results[device_type]
        if isinstance(result, BenchmarkError):
            # Only the first line -- the full multi-candidate failure
            # message (every provider tried, and why each one failed)
            # is several lines long and wrecks the table layout here.
            # `npu-bench run --device X` shows the complete message.
            summary = str(result).splitlines()[0]
            table.add_row(
                device_type.upper(), f"[red]{summary}[/red]", "-", "-", "-", "-", "-", "-"
            )
        else:
            memory = f"{result.peak_memory_mb:.0f} MB" if result.peak_memory_mb is not None else "-"
            power = f"{result.power_draw_w:.1f} W" if result.power_draw_w is not None else "-"
            table.add_row(
                device_type.upper(),
                result.provider,
                f"{result.mean_ms:.2f} ms",
                f"{result.p50_ms:.2f} ms",
                f"{result.p95_ms:.2f} ms",
                f"{result.throughput_ips:.1f}/s",
                memory,
                power,
            )

    # 8 columns of provider names + metrics don't fit legibly in
    # rich's narrower auto-detected widths (found by actually running
    # this: DmlExecutionProvider/CPUExecutionProvider got truncated to
    # "DmlExe…"/"CPUExe…"). A fixed, wider console avoids that without
    # depending on the real terminal's width.
    Console(width=120).print(table)


def _parse_batch_sizes(value: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise click.BadParameter(f"expected comma-separated integers, got {value!r}") from error
    if any(size < 1 for size in sizes):
        raise click.BadParameter("batch sizes must be >= 1")
    return sizes


@main.command()
@click.option(
    "--model",
    required=True,
    help="Path to an ONNX model, or a name from the built-in model zoo.",
)
@click.option(
    "--device",
    type=click.Choice(["npu", "gpu", "cpu"]),
    default="cpu",
    show_default=True,
    help="Device to sweep.",
)
@click.option(
    "--batch-sizes",
    default="1,2,4,8,16,32",
    show_default=True,
    callback=lambda ctx, param, value: _parse_batch_sizes(value),
    help="Comma-separated batch sizes to try.",
)
@click.option("--warmup", default=5, show_default=True, help="Untimed warmup runs per batch size.")
@click.option("--iterations", default=20, show_default=True, help="Timed runs per batch size.")
@_OUTPUT_OPTION
def sweep(
    model: str,
    device: str,
    batch_sizes: tuple[int, ...],
    warmup: int,
    iterations: int,
    output: Path | None,
) -> None:
    """Benchmark MODEL at several batch sizes and find the best throughput.

    A model whose exported batch dimension is fixed rather than
    dynamic will fail every batch size it wasn't exported to accept --
    see generate_dummy_inputs' doc comment. That failure aborts the
    sweep instead of being silently skipped, unlike `compare`'s
    per-device tolerance: a worse batch size winning because a better
    one quietly failed would defeat the point of sweeping at all.
    """
    model_path = _resolve_model(model)

    try:
        results = sweep_batch_sizes(
            model_path, device, batch_sizes, warmup=warmup, iterations=iterations
        )
    except (BenchmarkError, ModelZooError) as error:
        raise click.ClickException(str(error)) from error

    best = max(results, key=lambda r: r.throughput_ips)

    title = f"npu-bench: {model} on {device.upper()} -- batch size sweep"
    if output is not None:
        try:
            write_sweep_report(output, results, title=title)
        except ReportError as error:
            raise click.ClickException(str(error)) from error
        click.echo(f"Report written to {output}")

    table = Table(title=title)
    table.add_column("Batch", justify="right", style="bold")
    table.add_column("Mean latency", justify="right")
    table.add_column("Throughput", justify="right")

    for result in results:
        is_best = result.batch_size == best.batch_size
        # Plain ASCII, not an arrow glyph -- found by actually running
        # this: a Unicode arrow crashes with UnicodeEncodeError on a
        # legacy Windows console using the cp1252 codec.
        marker = " [green](best)[/green]" if is_best else ""
        table.add_row(
            str(result.batch_size),
            f"{result.mean_ms:.2f} ms",
            f"{result.throughput_ips:.1f}/s{marker}",
        )

    Console().print(table)


@main.command()
@click.option(
    "--model",
    required=True,
    help="A model-zoo name (not a file path) -- FP16/INT8 variants are resolved from it.",
)
@click.option(
    "--device",
    type=click.Choice(["npu", "gpu", "cpu"]),
    default="cpu",
    show_default=True,
    help="Device to benchmark.",
)
@click.option("--warmup", default=5, show_default=True, help="Untimed warmup runs per precision.")
@click.option("--iterations", default=20, show_default=True, help="Timed runs per precision.")
@_OUTPUT_OPTION
def quantize(model: str, device: str, warmup: int, iterations: int, output: Path | None) -> None:
    """Benchmark MODEL as FP32, FP16, and INT8 side by side.

    MODEL must be a model-zoo name, not an arbitrary file path: FP16
    is converted on the fly from the zoo's own FP32 file, and INT8 is
    looked up as a separate "<model>-int8" zoo entry, so both need the
    zoo's bookkeeping to resolve. Not every model has an INT8 entry,
    and FP16 conversion doesn't work for every architecture (verified:
    it fails to load afterward for bert-tiny, a transformer, though it
    works cleanly for mobilenetv2, a plain CNN) -- either shows its
    failure reason in the table rather than stopping the comparison.
    """
    if model not in MODEL_ZOO:
        raise click.ClickException(
            f"{model!r} isn't a zoo model ({', '.join(sorted(MODEL_ZOO))}). "
            "quantize needs a zoo name, not a file path, to resolve FP16/INT8 variants."
        )

    try:
        results = compare_precisions(model, device, warmup=warmup, iterations=iterations)
    except ModelZooError as error:
        raise click.ClickException(str(error)) from error

    title = f"npu-bench: {model} on {device.upper()} -- FP32 vs FP16 vs INT8"
    if output is not None:
        try:
            write_comparison_report(output, results, title=title)
        except ReportError as error:
            raise click.ClickException(str(error)) from error
        click.echo(f"Report written to {output}")

    table = Table(title=title)
    table.add_column("Precision", style="bold")
    table.add_column("Provider")
    table.add_column("Mean", justify="right")
    table.add_column("Throughput", justify="right")

    for precision in ("fp32", "fp16", "int8"):
        result = results[precision]
        if isinstance(result, (BenchmarkError, QuantizationError)):
            summary = str(result).splitlines()[0]
            table.add_row(precision.upper(), f"[red]{summary}[/red]", "-", "-")
        else:
            table.add_row(
                precision.upper(),
                result.provider,
                f"{result.mean_ms:.2f} ms",
                f"{result.throughput_ips:.1f}/s",
            )

    Console(width=100).print(table)


def _diff_cell(row: dict | None) -> str:
    if row is None:
        return "[dim](missing)[/dim]"
    if "error" in row:
        return f"[red]{row['error']}[/red]"
    return f"{row['mean_ms']:.2f} ms ({row['throughput_ips']:.1f}/s)"


def _diff_change(before: dict | None, after: dict | None) -> str:
    pct = throughput_pct_change(before, after)
    if pct is None:
        return "-"
    color = "green" if pct >= 0 else "red"
    sign = "+" if pct >= 0 else ""
    return f"[{color}]{sign}{pct:.1f}%[/{color}]"


@main.command()
@click.argument("before", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("after", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--max-regression",
    type=float,
    default=None,
    help="Exit with an error if any label's throughput dropped by more than this many "
    "percent -- for failing a CI job on a real performance regression.",
)
def diff(before: Path, after: Path, max_regression: float | None) -> None:
    """Diff two saved JSON reports by throughput, e.g. BEFORE and AFTER
    a driver update.

    Both files must come from a `--output *.json` run of `run`,
    `compare`, `sweep`, or `quantize` -- the Markdown/HTML report
    formats are meant to be read, not loaded back in, so only JSON
    round-trips. A label (device, precision, or batch size) missing
    from one side shows as "(missing)" instead of failing the whole
    diff -- useful for exactly the case this command exists for: a new
    NPU execution provider showing up after a driver update that
    simply wasn't there in the "before" report at all.
    """
    try:
        before_data = load_report(before)
        after_data = load_report(after)
        rows: list[DiffRow] = diff_reports(before_data, after_data)
    except ReportError as error:
        raise click.ClickException(str(error)) from error

    table = Table(title=f"npu-bench diff: {before_data['title']} -> {after_data['title']}")
    table.add_column("Label", style="bold")
    table.add_column("Before", justify="right")
    table.add_column("After", justify="right")
    table.add_column("Throughput change", justify="right")

    worst_label, worst_pct = None, None
    for row in rows:
        pct = throughput_pct_change(row.before, row.after)
        if pct is not None and (worst_pct is None or pct < worst_pct):
            worst_label, worst_pct = row.label, pct
        table.add_row(
            row.label.upper(),
            _diff_cell(row.before),
            _diff_cell(row.after),
            _diff_change(row.before, row.after),
        )

    Console(width=100).print(table)

    if max_regression is not None and worst_pct is not None and worst_pct < -max_regression:
        raise click.ClickException(
            f"{worst_label!r} throughput dropped by {-worst_pct:.1f}% "
            f"(limit: {max_regression:.1f}%)."
        )
