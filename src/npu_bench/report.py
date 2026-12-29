"""Report generation: render the dict/list shapes that compare_devices,
compare_precisions, and sweep_batch_sizes already produce as a
self-contained Markdown or HTML file, so a benchmark run leaves behind
something shareable instead of only a terminal table that scrolls away.

Markdown needs nothing beyond the standard library -- it's just a
table. HTML additionally embeds a throughput chart as a base64 PNG
(matplotlib, the optional "report" extra) so the file stays a single
attachment with no sibling image to lose track of.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from npu_bench.quantization import QuantizationError
from npu_bench.runner import BenchmarkError, BenchmarkResult

#: Either comparison function returns a value that's either a real
#: result or the (different) exception type explaining why that one
#: row failed -- report rendering only needs to tell "did this row
#: work", so both exception types are treated identically here.
_ResultOrError = BenchmarkResult | BenchmarkError | QuantizationError


class ReportError(RuntimeError):
    """Raised when a report can't be produced -- an unrecognized file
    extension, or an HTML report requested without matplotlib
    installed."""


def _is_error(value: _ResultOrError) -> bool:
    return isinstance(value, (BenchmarkError, QuantizationError))


def _chart_png(labels: list[str], throughputs: list[float], *, ylabel: str) -> bytes:
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless -- no display/GUI backend needed to render a PNG
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ReportError(
            "HTML reports need matplotlib -- install npu-bench[report]."
        ) from error

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, throughputs, color="#4c72b0")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=120)
    plt.close(fig)
    return buffer.getvalue()


def _png_data_uri(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _html_document(title: str, table_html: str, chart_png: bytes | None) -> str:
    chart_html = (
        f'<img alt="Throughput chart" src="{_png_data_uri(chart_png)}">' if chart_png else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #222; }}
table {{ border-collapse: collapse; margin-top: 1rem; }}
th, td {{ border: 1px solid #ccc; padding: 0.4rem 0.8rem; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ background: #f0f0f0; }}
.error {{ color: #a33; font-style: italic; text-align: left; }}
</style>
</head>
<body>
<h1>{title}</h1>
{chart_html}
{table_html}
</body>
</html>
"""


def _comparison_row(label: str, result: _ResultOrError) -> tuple[str, ...]:
    if _is_error(result):
        # Only the first line -- the full message (every execution
        # provider tried, and why each failed) can run several lines,
        # which is fine in a terminal's ClickException but wrecks a
        # table row.
        return (label.upper(), str(result).splitlines()[0], "", "", "", "", "", "")
    memory = f"{result.peak_memory_mb:.0f} MB" if result.peak_memory_mb is not None else "-"
    power = f"{result.power_draw_w:.1f} W" if result.power_draw_w is not None else "-"
    return (
        label.upper(),
        result.provider,
        f"{result.mean_ms:.2f} ms",
        f"{result.p50_ms:.2f} ms",
        f"{result.p95_ms:.2f} ms",
        f"{result.throughput_ips:.1f}/s",
        memory,
        power,
    )


_COMPARISON_HEADERS = (
    "Label",
    "Provider",
    "Mean",
    "p50",
    "p95",
    "Throughput",
    "Memory",
    "GPU power",
)


def render_comparison_markdown(results: dict[str, _ResultOrError], *, title: str) -> str:
    """Renders a `compare_devices`/`compare_precisions` result dict as a
    Markdown table, keyed by whatever label the caller used (device
    type, or precision name)."""
    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(_COMPARISON_HEADERS) + " |")
    lines.append("|" + "|".join(["---"] * len(_COMPARISON_HEADERS)) + "|")
    for label, result in results.items():
        row = _comparison_row(label, result)
        if _is_error(result):
            row = (row[0], f"_{row[1]}_", "-", "-", "-", "-", "-", "-")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


def render_comparison_html(
    results: dict[str, _ResultOrError], *, title: str, chart: bool = True
) -> str:
    """Renders the same data as `render_comparison_markdown`, plus a
    throughput bar chart, as a single self-contained HTML document."""
    header_html = "".join(f"<th>{h}</th>" for h in _COMPARISON_HEADERS)
    body_rows = []
    for label, result in results.items():
        row = _comparison_row(label, result)
        if _is_error(result):
            cells = f'<td>{row[0]}</td><td class="error">{row[1]}</td>' + "<td>-</td>" * 6
        else:
            cells = "".join(f"<td>{cell}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    table_html = (
        f"<table><thead><tr>{header_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )

    chart_png = None
    if chart:
        working = {label: r for label, r in results.items() if not _is_error(r)}
        if working:
            chart_png = _chart_png(
                [label.upper() for label in working],
                [r.throughput_ips for r in working.values()],
                ylabel="Throughput (inferences/sec)",
            )

    return _html_document(title, table_html, chart_png)


def render_sweep_markdown(results: list[BenchmarkResult], *, title: str) -> str:
    """Renders a `sweep_batch_sizes` result list as a Markdown table,
    ordered the same way the list already is (by batch size)."""
    lines = [f"# {title}", ""]
    lines.append("| Batch | Mean latency | Throughput |")
    lines.append("|---|---|---|")
    best = max(results, key=lambda r: r.throughput_ips) if results else None
    for result in results:
        marker = " **(best)**" if result is best else ""
        throughput = f"{result.throughput_ips:.1f}/s{marker}"
        lines.append(f"| {result.batch_size} | {result.mean_ms:.2f} ms | {throughput} |")
    lines.append("")
    return "\n".join(lines)


def render_sweep_html(results: list[BenchmarkResult], *, title: str, chart: bool = True) -> str:
    """Renders the same data as `render_sweep_markdown`, plus a
    throughput-vs-batch-size chart, as a single HTML document."""
    best = max(results, key=lambda r: r.throughput_ips) if results else None
    body_rows = []
    for result in results:
        marker = " (best)" if result is best else ""
        body_rows.append(
            f"<tr><td>{result.batch_size}</td><td>{result.mean_ms:.2f} ms</td>"
            f"<td>{result.throughput_ips:.1f}/s{marker}</td></tr>"
        )
    table_html = (
        "<table><thead><tr><th>Batch</th><th>Mean latency</th><th>Throughput</th></tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )

    chart_png = None
    if chart and results:
        chart_png = _chart_png(
            [str(r.batch_size) for r in results],
            [r.throughput_ips for r in results],
            ylabel="Throughput (inferences/sec)",
        )

    return _html_document(title, table_html, chart_png)


def _comparison_row_dict(result: _ResultOrError) -> dict[str, Any]:
    """The row shapes a JSON report can round-trip through `load_report`
    and `diff_reports` -- plain JSON-serializable values only, no
    BenchmarkResult/exception objects (those don't survive a save/load
    round trip, and diffing a *later* run against this one has no
    reason to expect the same object types anyway)."""
    if _is_error(result):
        return {"error": str(result).splitlines()[0]}
    return {
        "provider": result.provider,
        "mean_ms": result.mean_ms,
        "p50_ms": result.p50_ms,
        "p95_ms": result.p95_ms,
        "throughput_ips": result.throughput_ips,
        "peak_memory_mb": result.peak_memory_mb,
        "power_draw_w": result.power_draw_w,
    }


def render_comparison_json(results: dict[str, _ResultOrError], *, title: str) -> dict[str, Any]:
    """Renders the same data as `render_comparison_markdown` as a plain
    JSON-serializable dict -- meant to be loaded back later (see
    `load_report`/`diff_reports`), not read directly like the Markdown
    /HTML reports."""
    return {
        "kind": "comparison",
        "title": title,
        "rows": {label: _comparison_row_dict(result) for label, result in results.items()},
    }


def render_sweep_json(results: list[BenchmarkResult], *, title: str) -> dict[str, Any]:
    """Renders a `sweep_batch_sizes` result list the same way, keyed by
    batch size (as a string -- JSON object keys are always strings)."""
    return {
        "kind": "sweep",
        "title": title,
        "rows": {
            str(result.batch_size): {
                "mean_ms": result.mean_ms,
                "throughput_ips": result.throughput_ips,
            }
            for result in results
        },
    }


_RENDERERS = {
    ".md": (render_comparison_markdown, render_sweep_markdown, False),
    ".markdown": (render_comparison_markdown, render_sweep_markdown, False),
    ".html": (render_comparison_html, render_sweep_html, False),
    ".htm": (render_comparison_html, render_sweep_html, False),
    ".json": (render_comparison_json, render_sweep_json, True),
}


def write_comparison_report(
    path: str | Path, results: dict[str, _ResultOrError], *, title: str
) -> None:
    """Writes `results` (a `compare_devices`/`compare_precisions`
    return value) to `path`, choosing a format by its extension."""
    comparison_renderer, _, is_json = _renderer_for(path)
    content = comparison_renderer(results, title=title)
    text = json.dumps(content, indent=2) if is_json else content
    Path(path).write_text(text, encoding="utf-8")


def write_sweep_report(path: str | Path, results: list[BenchmarkResult], *, title: str) -> None:
    """Writes `results` (a `sweep_batch_sizes` return value) to `path`,
    choosing a format by its extension."""
    _, sweep_renderer, is_json = _renderer_for(path)
    content = sweep_renderer(results, title=title)
    text = json.dumps(content, indent=2) if is_json else content
    Path(path).write_text(text, encoding="utf-8")


def _renderer_for(path: str | Path) -> tuple:
    suffix = Path(path).suffix.lower()
    try:
        return _RENDERERS[suffix]
    except KeyError:
        raise ReportError(
            f"Don't know how to write a report with extension {suffix!r} -- "
            f"use one of {', '.join(sorted(_RENDERERS))}."
        ) from None


def load_report(path: str | Path) -> dict[str, Any]:
    """Loads a JSON report written by `write_comparison_report`/
    `write_sweep_report` (`--output *.json`) back into the dict shape
    `render_comparison_json`/`render_sweep_json` produced."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReportError(f"Can't read {path!s} as a JSON report: {error}") from error
    if not isinstance(data, dict) or "kind" not in data or "rows" not in data:
        raise ReportError(
            f"{path!s} doesn't look like a report npu-bench wrote -- missing "
            "'kind'/'rows'. Only a JSON report (--output *.json) can be diffed."
        )
    return data


@dataclass(frozen=True)
class DiffRow:
    """One label's before/after comparison -- `before`/`after` are the
    raw JSON row dicts (see `_comparison_row_dict`/`render_sweep_json`),
    `None` when that label is missing from one side entirely (e.g. a
    device or precision that didn't exist in an older report)."""

    label: str
    before: dict[str, Any] | None
    after: dict[str, Any] | None


def throughput_pct_change(
    before: dict[str, Any] | None, after: dict[str, Any] | None
) -> float | None:
    """The percentage change in throughput from `before` to `after`.
    None when either side is missing or errored (nothing to compare),
    or `before`'s throughput was zero or negative (nothing meaningful
    to express as a percentage change)."""
    if before is None or after is None or "error" in before or "error" in after:
        return None
    before_tp = before["throughput_ips"]
    if before_tp <= 0:
        return None
    return (after["throughput_ips"] - before_tp) / before_tp * 100


def diff_reports(before: dict[str, Any], after: dict[str, Any]) -> list[DiffRow]:
    """Pairs up `before`/`after` (two `load_report` results) by label,
    preserving `before`'s label order and appending any labels `after`
    introduced that `before` didn't have.

    Raises ReportError if the two reports aren't the same kind --
    diffing a device comparison against a batch-size sweep isn't
    meaningful, even though both happen to be dicts of the same shape.
    """
    if before["kind"] != after["kind"]:
        raise ReportError(
            f"Can't diff a {before['kind']!r} report against a {after['kind']!r} "
            "report -- they're not the same shape."
        )
    labels = list(before["rows"]) + [
        label for label in after["rows"] if label not in before["rows"]
    ]
    return [
        DiffRow(label, before["rows"].get(label), after["rows"].get(label)) for label in labels
    ]
