"""report.json, the rows of docs/EVAL.md and the CLI. The numbers of the test run read by eye."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from noseme_ml.eval.harness import EvalResult
from noseme_ml.eval.metrics import Stat
from noseme_ml.eval.report import COLUMNS, report, table_row, update_table

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ("front", "right45", "left45", "right90", "left90")


def block(offset: float) -> dict:
    """Cell values 1 to 10 plus ``offset`` in mm; each stat is (v, v + 0.5, v + 1)."""
    names = ("face", "nose", "pronasale", "tip_projection", "alar_base_width")
    values = iter(range(1, 11))
    return {
        align: {m: Stat(v := next(values) + offset, v + 0.5, v + 1.0) for m in names}
        for align in ("rigid", "none")
    }


@pytest.fixture
def result():
    return EvalResult(48, 2, block(0), block(10), Stat(0.97, 0.98, 1.01), Stat(0.25, 0.26, 0.30))


def test_a_row_has_a_cell_per_column_and_the_numbers_of_the_run_in_the_order_of_the_header(result):
    row = table_row(result, "run1", "fitter", 3, VIEWS)
    assert row == (
        "| run1 | fitter | 5 | 3 | 48 (2) | 1.00 / 1.50 / 2.00 | 2.00 / 2.50 / 3.00 | 6.00 / 6.50 / 7.00"
        " | 7.00 / 7.50 / 8.00 | 3.00 / 3.50 / 4.00 | 4.00 / 4.50 / 5.00 | 5.00 / 5.50 / 6.00"
        " | 11.00 / 11.50 / 12.00 | 12.00 / 12.50 / 13.00 | 16.00 / 16.50 / 17.00 | 17.00 / 17.50 / 18.00"
        " | 0.970 / 0.980 / 1.010 | 0.250 / 0.260 / 0.300 |"
    )
    assert row.count(" | ") + 1 == len(COLUMNS)


def test_the_table_of_docs_eval_md_has_the_columns_the_rows_are_written_in():
    lines = (ROOT / "docs" / "EVAL.md").read_text().splitlines()
    assert "| " + " | ".join(COLUMNS) + " |" in lines


def test_a_run_of_a_new_tag_is_added_and_a_rerun_of_a_tag_replaces_its_row(tmp_path, result):
    doc = tmp_path / "EVAL.md"
    doc.write_text("# Eval\n\n| tag | fitter |\n|---|---|\n| a | mean |\n")
    update_table(doc, "b", "| b | mean |")
    update_table(doc, "a", "| a | fitter |")
    update_table(doc, "ab", "| ab | fitter |")  # a tag that only starts like another is another tag
    assert doc.read_text().splitlines()[2:] == [
        "| tag | fitter |",
        "|---|---|",
        "| a | fitter |",
        "| b | mean |",
        "| ab | fitter |",
    ]


def test_the_report_holds_the_settings_and_every_number_and_is_plain_json(result):
    data = json.loads(json.dumps(report(result, "run1", "fitter", 3, VIEWS)))
    assert (data["tag"], data["fitter"], data["seed"], data["views"]) == ("run1", "fitter", 3, list(VIEWS))
    assert (data["n_heads"], data["n_failed"]) == (48, 2)
    assert data["errors_mm"]["rigid"]["face"] == {"mean": 1.0, "median": 1.5, "p95": 2.0}
    assert data["errors_true_scale_mm"]["none"]["nose"]["mean"] == 17.0
    assert data["scale"]["mean"] == 0.97
    assert data["fit_seconds"]["p95"] == 0.30


def cli():
    spec = importlib.util.spec_from_file_location("eval_cli", ROOT / "scripts" / "eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_dev_set_says_it_is_not_available_yet_and_exits_with_an_error():
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "eval.py"), "--set", "dev", "--tag", "x"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert run.returncode != 0
    assert "not available yet" in run.stderr


def test_a_tag_that_could_leave_the_run_folder_is_refused():
    with pytest.raises(SystemExit):
        cli().main(["--set", "synth", "--tag", "../x"])


@pytest.mark.assets
def test_a_run_of_the_mean_head_writes_the_report_and_its_row(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    shutil.copy(ROOT / "docs" / "EVAL.md", tmp_path / "docs" / "EVAL.md")
    module = cli()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    assert module.main(["--set", "synth", "--tag", "t1", "--n", "2", "--fitter", "mean"]) == 0
    data = json.loads((tmp_path / "runs" / "eval" / "t1" / "report.json").read_text())
    assert (data["fitter"], data["n_heads"], data["views"]) == ("mean", 2, ["front", "right45", "left45"])
    assert data["errors_mm"]["rigid"]["face"]["mean"] > 0
    assert (
        (tmp_path / "docs" / "EVAL.md")
        .read_text()
        .splitlines()[-1]
        .startswith("| t1 | mean | 3 | 0 | 2 (0) |")
    )
