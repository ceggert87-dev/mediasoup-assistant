"""Tests for ``app.evaluation.viewer``.

The summary logic is tested directly; the page is run with Streamlit's ``AppTest``
(no browser) against small judge result files in a temporary folder.

Tests are grouped in one class per function under test. Test names follow
``test_<scenario>_<expected_result>``.
"""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.evaluation import viewer
from app.evaluation.viewer import check_names, failures, list_runs, load_run, summarize

RESULTS_CSV = """file,question,answer,total_score,answer_relevant,answer_relevant_justification,answer_citations,answer_citations_justification
a.json,Is NACK supported?,Yes.,0.9,True,On topic.,False,No link given.
b.json,How to build?,Run make.,0.6,True,On topic.,,
c.json,What is RTCP?,A protocol.,0.3,False,Off topic.,False,No link given.
"""


def _write_run(eval_dir: Path, name: str, content: str = RESULTS_CSV) -> Path:
    eval_dir.mkdir(exist_ok=True)
    path = eval_dir / name
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def run(tmp_path) -> pd.DataFrame:
    return load_run(_write_run(tmp_path, "20261217_143600.csv"))


class TestListRuns:
    def test_result_and_summary_files_returns_results_newest_first(self, tmp_path):
        for name in ["20261201_100000.csv", "20261201_100000_summary.csv", "20261217_143600.csv"]:
            _write_run(tmp_path, name)

        assert [path.name for path in list_runs(tmp_path)] == ["20261217_143600.csv", "20261201_100000.csv"]

    def test_missing_folder_returns_no_runs(self, tmp_path):
        assert list_runs(tmp_path / "missing") == []


class TestSummarize:
    def test_check_columns_are_found_by_justification_partner(self, run):
        assert check_names(run) == ["answer_relevant", "answer_citations"]

    def test_checks_return_pass_rate_and_failures_ignoring_ungraded(self, run):
        summary = summarize(run).set_index("check")

        assert summary.loc["answer_relevant", "pass_rate"] == pytest.approx(2 / 3)
        assert summary.loc["answer_relevant", "failed"] == 1
        # b.json has no grade for citations, so only 2 answers count.
        assert summary.loc["answer_citations", "graded"] == 2
        assert summary.loc["answer_citations", "pass_rate"] == 0

    def test_failures_returns_only_failed_answers(self, run):
        assert list(failures(run, "answer_citations")["file"]) == ["a.json", "c.json"]


class TestPage:
    @pytest.fixture
    def page(self, tmp_path, monkeypatch) -> AppTest:
        monkeypatch.chdir(tmp_path)  # the viewer reads ``evaluations/`` relative to where it runs
        return AppTest.from_file(str(Path(viewer.__file__)), default_timeout=30)

    def test_no_results_shows_hint(self, page):
        page.run()

        assert not page.exception
        assert "eval-judge" in page.info[0].value

    def test_two_runs_render_metrics_and_comparison_without_errors(self, page, tmp_path):
        _write_run(tmp_path / "evaluations", "20261201_100000.csv")
        _write_run(tmp_path / "evaluations", "20261217_143600.csv")

        page.run()

        assert not page.exception
        assert [metric.label for metric in page.metric] == ["Average score", "Checks passed", "Answers graded"]
        assert page.metric[2].value == "3"
