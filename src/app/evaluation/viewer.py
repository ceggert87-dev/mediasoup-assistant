"""Streamlit viewer for the LLM judge results in ``evaluations/``.

Run it with ``uv run eval-viewer``. Pick a judge run in the sidebar, then click
a check to see the answers that failed it, or an answer to see all its checks.
"""

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from app.evaluation import EVAL_DIR

JUSTIFICATION_SUFFIX = "_justification"
GOOD_PASS_RATE = 0.8
OK_PASS_RATE = 0.5


# ----- Loading and summarising (no Streamlit) -----


def list_runs(eval_dir: Path = EVAL_DIR) -> list[Path]:
    """Result files of all judge runs, newest first (``*_summary.csv`` excluded)."""
    if not eval_dir.is_dir():
        return []
    results = [path for path in eval_dir.glob("*.csv") if not path.stem.endswith("_summary")]
    return sorted(results, reverse=True)


def check_names(df: pd.DataFrame) -> list[str]:
    """The checks in a results table: every column that has a ``<check>_justification`` partner."""
    return [
        column.removesuffix(JUSTIFICATION_SUFFIX)
        for column in df.columns
        if column.endswith(JUSTIFICATION_SUFFIX) and column.removesuffix(JUSTIFICATION_SUFFIX) in df.columns
    ]


def _to_bool(value) -> bool | None:
    """CSV cell → True / False, or None if the judge didn't report this check."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def load_run(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for check in check_names(df):
        df[check] = df[check].map(_to_bool).astype(object)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per check: pass rate (0–1), number of failed and graded answers."""
    rows = []
    for check in check_names(df):
        graded = df[check].dropna().astype(bool)
        rows.append(
            {
                "check": check,
                "pass_rate": graded.mean() if len(graded) else float("nan"),
                "failed": int((~graded).sum()),
                "graded": len(graded),
            }
        )
    return pd.DataFrame(rows, columns=["check", "pass_rate", "failed", "graded"])


def failures(df: pd.DataFrame, check: str) -> pd.DataFrame:
    """The answers that failed ``check``."""
    return df[df[check].map(lambda value: value is False)]


def status(pass_rate: float) -> str:
    if pd.isna(pass_rate):
        return "⚪"
    if pass_rate >= GOOD_PASS_RATE:
        return "🟢"
    if pass_rate >= OK_PASS_RATE:
        return "🟠"
    return "🔴"


def run_label(path: Path) -> str:
    """``20261217_143600.csv`` → ``17 Dec 2026, 14:36``."""
    try:
        return datetime.strptime(path.stem, "%Y%m%d_%H%M%S").strftime("%d %b %Y, %H:%M")
    except ValueError:
        return path.stem


# ----- Page -----


def _mark(value) -> str:
    return {True: "✅", False: "❌"}.get(value, "–")


def render_answer(row: pd.Series, checks: list[str]) -> None:
    """Question, answer and every check with the judge's reasoning."""
    st.markdown(f"**Question:** {row['question']}")
    st.caption(f"Score {row['total_score']:.2f} · {row['file']}")

    for check in checks:
        justification = row.get(f"{check}{JUSTIFICATION_SUFFIX}", "")
        text = f"**{check}**: {justification}"
        if row[check] is True:
            st.success(text, icon="✅")
        elif row[check] is False:
            st.error(text, icon="❌")
        else:
            st.info(f"**{check}**: not graded", icon="➖")

    with st.container(border=True):
        st.markdown(row["answer"])


def render_metrics(df: pd.DataFrame, previous: pd.DataFrame | None) -> None:
    def overall_pass_rate(frame: pd.DataFrame) -> float:
        values = frame[check_names(frame)].stack().dropna().astype(bool)
        return values.mean() if len(values) else float("nan")

    score, pass_rate = df["total_score"].mean(), overall_pass_rate(df)
    score_delta = pass_delta = None
    if previous is not None:
        score_delta = f"{score - previous['total_score'].mean():+.2f}"
        pass_delta = f"{(pass_rate - overall_pass_rate(previous)) * 100:+.0f} %"

    col_score, col_pass, col_count = st.columns(3)
    col_score.metric("Average score", f"{score:.2f}", score_delta, border=True)
    col_pass.metric("Checks passed", f"{pass_rate:.0%}", pass_delta, border=True)
    col_count.metric("Answers graded", len(df), border=True)


def render_by_check(df: pd.DataFrame, previous: pd.DataFrame | None) -> None:
    summary = summarize(df)
    table = pd.DataFrame(
        {
            "": summary["pass_rate"].map(status),
            "Check": summary["check"],
            "Pass rate": summary["pass_rate"] * 100,
            "Failed": summary["failed"],
        }
    )
    if previous is not None:
        previous_rates = summarize(previous).set_index("check")["pass_rate"]
        change = (summary["pass_rate"] - summary["check"].map(previous_rates)) * 100
        table["vs. previous run"] = change.map(lambda value: "–" if pd.isna(value) else f"{value:+.0f} %")

    st.caption("Click a check to see the answers that failed it.")
    event = st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="checks_table",
        column_config={
            "": st.column_config.TextColumn(width="small"),
            "Pass rate": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
        },
    )

    if not event.selection.rows:
        return

    check = summary["check"].iloc[event.selection.rows[0]]
    failed = failures(df, check)
    st.subheader(f"Failed: {check}")
    if failed.empty:
        st.success("No answer failed this check.")
        return

    for _, row in failed.iterrows():
        with st.expander(f"❌ {row['question']}  ·  score {row['total_score']:.2f}"):
            st.error(row[f"{check}{JUSTIFICATION_SUFFIX}"], icon="⚖️")
            st.markdown("**Question**")
            st.markdown(row["question"])
            st.markdown("**Answer**")
            with st.container(border=True):
                st.markdown(row["answer"])
            st.caption(row["file"])


def render_by_answer(df: pd.DataFrame) -> None:
    checks = check_names(df)
    table = pd.DataFrame({"Question": df["question"], "Score": df["total_score"]})
    for check in checks:
        table[check] = df[check].map(_mark)

    st.caption("Click an answer to see the judge's reasoning for every check.")
    event = st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="answers_table",
        column_config={
            "Question": st.column_config.TextColumn(width="large"),
            "Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        },
    )

    if event.selection.rows:
        render_answer(df.iloc[event.selection.rows[0]], checks)


def render_page() -> None:
    st.set_page_config(page_title="Evaluation results", page_icon="⚖️", layout="wide")
    st.title("⚖️ Evaluation results")

    runs = list_runs()
    if not runs:
        st.info("No judge results yet. Run `uv run eval-answers`, then `uv run eval-judge`.")
        return

    with st.sidebar:
        selected = st.selectbox("Judge run", runs, format_func=run_label)
        index = runs.index(selected)
        previous_path = runs[index + 1] if index + 1 < len(runs) else None
        st.caption(f"Compared with: {run_label(previous_path)}" if previous_path else "No earlier run to compare with.")

    df = load_run(selected)
    previous = load_run(previous_path) if previous_path else None

    render_metrics(df, previous)
    tab_checks, tab_answers = st.tabs(["By check", "By answer"])
    with tab_checks:
        render_by_check(df, previous)
    with tab_answers:
        render_by_answer(df)


def main() -> None:
    """Entry point for ``uv run eval-viewer``: starts Streamlit with this file."""
    from app.ui.launcher import launch

    launch(Path(__file__))


# Streamlit runs this file as ``__main__``; importing it (e.g. for the entry point) renders nothing.
if __name__ == "__main__":
    render_page()
