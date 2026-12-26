"""Tests for report generation. HTML chart rendering exercises the
real matplotlib Agg backend (no display needed, no mocking) --
everything else here is pure string/file assembly, matching the rest
of the test suite's "fake the slow/external bits, exercise the real
logic" approach."""

from __future__ import annotations

from pathlib import Path

import pytest

from npu_bench.quantization import QuantizationError
from npu_bench.report import (
    ReportError,
    render_comparison_html,
    render_comparison_markdown,
    render_sweep_html,
    render_sweep_markdown,
    write_comparison_report,
    write_sweep_report,
)
from npu_bench.runner import BenchmarkError, BenchmarkResult


def _result(**overrides) -> BenchmarkResult:
    defaults = dict(
        model="m.onnx",
        device="cpu",
        provider="CPUExecutionProvider",
        warmup_runs=5,
        latencies_ms=(10.0, 12.0, 11.0),
    )
    return BenchmarkResult(**{**defaults, **overrides})


class TestRenderComparisonMarkdown:
    def test_includes_the_title_as_a_heading(self) -> None:
        markdown = render_comparison_markdown({"cpu": _result()}, title="npu-bench: m.onnx")
        assert markdown.startswith("# npu-bench: m.onnx")

    def test_includes_a_row_per_label(self) -> None:
        markdown = render_comparison_markdown(
            {"npu": _result(device="npu"), "cpu": _result(device="cpu")}, title="t"
        )
        assert "NPU" in markdown
        assert "CPU" in markdown

    def test_shows_metrics_for_a_working_result(self) -> None:
        markdown = render_comparison_markdown({"cpu": _result()}, title="t")
        assert "CPUExecutionProvider" in markdown
        assert "11.00 ms" in markdown  # mean of 10, 12, 11

    def test_shows_the_first_line_of_an_error_in_italics(self) -> None:
        error = BenchmarkError("No execution provider for 'npu'.\nTried:\n  - a: b")
        markdown = render_comparison_markdown({"npu": error}, title="t")
        assert "_No execution provider for 'npu'._" in markdown
        assert "Tried" not in markdown

    def test_treats_a_quantization_error_the_same_as_a_benchmark_error(self) -> None:
        error = QuantizationError("FP16 conversion produced a model that can't load")
        markdown = render_comparison_markdown({"fp16": error}, title="t")
        assert "_FP16 conversion produced a model that can't load_" in markdown

    def test_shows_memory_and_power_when_present(self) -> None:
        markdown = render_comparison_markdown(
            {"gpu": _result(device="gpu", peak_memory_mb=512.0, power_draw_w=45.5)}, title="t"
        )
        assert "512 MB" in markdown
        assert "45.5 W" in markdown

    def test_shows_a_dash_when_memory_and_power_are_absent(self) -> None:
        markdown = render_comparison_markdown({"cpu": _result()}, title="t")
        lines = [line for line in markdown.splitlines() if "CPUExecutionProvider" in line]
        assert "| - | - |" in lines[0]


class TestRenderComparisonHtml:
    def test_is_a_well_formed_html_document(self) -> None:
        html = render_comparison_html({"cpu": _result()}, title="t")
        assert html.startswith("<!DOCTYPE html>")
        assert "<table>" in html
        assert "</html>" in html

    def test_embeds_a_chart_as_a_base64_png_by_default(self) -> None:
        html = render_comparison_html({"cpu": _result()}, title="t")
        assert "data:image/png;base64," in html

    def test_chart_false_skips_the_image(self) -> None:
        html = render_comparison_html({"cpu": _result()}, title="t", chart=False)
        assert "data:image/png;base64," not in html

    def test_skips_the_chart_when_every_row_errored(self) -> None:
        html = render_comparison_html({"npu": BenchmarkError("nope")}, title="t")
        assert "data:image/png;base64," not in html

    def test_marks_an_error_row_with_the_error_class(self) -> None:
        html = render_comparison_html({"npu": BenchmarkError("nope")}, title="t")
        assert 'class="error"' in html
        assert "nope" in html


class TestRenderSweepMarkdown:
    def test_includes_a_row_per_batch_size(self) -> None:
        markdown = render_sweep_markdown(
            [_result(batch_size=1), _result(batch_size=4)], title="t"
        )
        assert "| 1 |" in markdown
        assert "| 4 |" in markdown

    def test_marks_the_highest_throughput_entry_as_best(self) -> None:
        # batch=1 at mean 11ms -> ~90.9/s; batch=4 at mean 11ms -> ~363.6/s
        markdown = render_sweep_markdown(
            [_result(batch_size=1), _result(batch_size=4)], title="t"
        )
        best_line = next(line for line in markdown.splitlines() if "best" in line)
        assert "| 4 |" in best_line

    def test_handles_an_empty_result_list(self) -> None:
        markdown = render_sweep_markdown([], title="t")
        assert "# t" in markdown


class TestRenderSweepHtml:
    def test_embeds_a_chart_by_default(self) -> None:
        html = render_sweep_html([_result(batch_size=1), _result(batch_size=4)], title="t")
        assert "data:image/png;base64," in html

    def test_handles_an_empty_result_list_without_a_chart(self) -> None:
        html = render_sweep_html([], title="t")
        assert "data:image/png;base64," not in html
        assert "<table>" in html


class TestWriteComparisonReport:
    def test_writes_markdown_for_an_md_extension(self, tmp_path: Path) -> None:
        path = tmp_path / "report.md"
        write_comparison_report(path, {"cpu": _result()}, title="t")
        assert path.read_text(encoding="utf-8").startswith("# t")

    def test_writes_html_for_an_html_extension(self, tmp_path: Path) -> None:
        path = tmp_path / "report.html"
        write_comparison_report(path, {"cpu": _result()}, title="t")
        assert path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")

    def test_rejects_an_unknown_extension(self, tmp_path: Path) -> None:
        path = tmp_path / "report.pdf"
        with pytest.raises(ReportError, match=r"\.pdf"):
            write_comparison_report(path, {"cpu": _result()}, title="t")


class TestWriteSweepReport:
    def test_writes_markdown_for_an_md_extension(self, tmp_path: Path) -> None:
        path = tmp_path / "sweep.md"
        write_sweep_report(path, [_result(batch_size=1)], title="t")
        assert path.read_text(encoding="utf-8").startswith("# t")

    def test_writes_html_for_an_html_extension(self, tmp_path: Path) -> None:
        path = tmp_path / "sweep.html"
        write_sweep_report(path, [_result(batch_size=1)], title="t")
        assert path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
