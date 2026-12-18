"""LLM judge: grade the agent's logged answers against a checklist.

Reads the answers logged by ``uv run eval-answers``, lets a second model grade
each one, and writes two CSV files to ``evaluations/``:

* ``<timestamp>.csv``: every check and its justification, per answer
* ``<timestamp>_summary.csv``: the mean of each check and of the total score

Run it with::

    uv run eval-judge                    # answers to generated questions
    uv run eval-judge --manual           # answers to the hand-written questions
"""

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from anthropic import AsyncAnthropic
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.settings import ModelSettings
from tqdm import tqdm

from app import evaluation
from app.evaluation import EVAL_DIR
from app.mediasoup_agent import AGENT_NAME

JUDGE_MODEL = "claude-sonnet-5-5"

EVALUATION_PROMPT = """
Use this checklist to evaluate the quality of an AI agent's answer (<ANSWER>) to a user question (<QUESTION>).
We also include the entire log (<LOG>) for analysis.

For each item, check if the condition is met.

Checklist:

- instructions_follow: The agent followed the user's instructions (in <INSTRUCTIONS>)
- instructions_avoid: The agent avoided doing things it was told not to do
- answer_relevant: The response directly addresses the user's question
- answer_clear: The answer is clear and correct
- answer_citations: The response includes proper citations or sources when required
- completeness: The response is complete and covers all key aspects of the request, including important remarks that were not asked directly, but are essential
- tool_call_search: Is the search tool invoked?
- code_searched_if_needed: Was the code accessed if the question warrants it? Always true if it was not necessary.

Output true/false for each check and provide a short explanation for your judgment.
Additionally, create a total score from 0.0 (worst) to 1.0 (best) for the answer, which is based on:
- How well each criteria was fulfilled
- How efficient the tokens were used -> precise answers with relevant information, or fluff text driving costs up?

Note that the fuzzer and testing code cannot be accessed by the agent and that it cannot access the web. 
Do not count it as a false check if the information was not available with these constraints.
""".strip()

USER_PROMPT_FORMAT = """
<INSTRUCTIONS>{instructions}</INSTRUCTIONS>
<QUESTION>{question}</QUESTION>
<ANSWER>{answer}</ANSWER>
<LOG>{log}</LOG>
""".strip()


class EvaluationCheck(BaseModel):
    check_name: str
    justification: str
    check_pass: bool


class EvaluationChecklist(BaseModel):
    checklist: list[EvaluationCheck]
    summary: str
    total_score: float


def create_eval_agent(client: AsyncAnthropic | None = None, model: str = JUDGE_MODEL) -> Agent:
    client = client or AsyncAnthropic()
    eval_model = AnthropicModel(model, provider=AnthropicProvider(anthropic_client=client))
    return Agent(
        name="eval_agent_v2",
        instructions=EVALUATION_PROMPT,
        output_type=EvaluationChecklist,
        model=eval_model,
        model_settings=ModelSettings(temperature=0.0),
    )


# ----- Reading logs -----


def load_log_file(log_file: Path) -> dict:
    with open(log_file, encoding="utf-8") as f_in:
        log_data = json.load(f_in)
        log_data["log_file"] = log_file
        return log_data


def load_eval_set(log_dir: Path, agent_name: str = AGENT_NAME, source: str = "ai-generated") -> list[dict]:
    """All logged runs of ``agent_name`` whose question came from ``source``."""
    eval_set = []

    for log_file in sorted(log_dir.glob("*.json")):
        if agent_name not in log_file.name:
            continue

        log_record = load_log_file(log_file)
        if log_record["source"] != source:
            continue

        eval_set.append(log_record)

    return eval_set


def instructions_text(system_prompt) -> str:
    """The plain prompt text; newer pydantic-ai versions log a list of instruction objects."""
    if isinstance(system_prompt, list):
        return "\n".join(
            item["instruction"] if isinstance(item, dict) else str(item) for item in system_prompt
        )
    return str(system_prompt)


def simplify_log_messages(messages: list[dict]) -> list[dict]:
    """Drop ids, timestamps and search results from the log to save tokens."""
    log_simplified = []

    for m in messages:
        parts = []

        for original_part in m["parts"]:
            part = original_part.copy()
            kind = part["part_kind"]

            if kind == "user-prompt":
                part.pop("timestamp", None)
            if kind == "tool-call":
                part.pop("tool_call_id", None)
            if kind == "tool-return":
                part.pop("tool_call_id", None)
                part.pop("metadata", None)
                part.pop("timestamp", None)
                # Replace actual search results with placeholder to save tokens
                part["content"] = "RETURN_RESULTS_REDACTED"
            if kind == "text":
                part.pop("id", None)
            if kind == "thinking":
                # Opaque, very long and meaningless to the judge
                part.pop("signature", None)

            parts.append(part)

        message = {
            "kind": m["kind"],
            "parts": parts,
        }

        log_simplified.append(message)
    return log_simplified


# ----- Judging -----


def build_user_prompt(log_record: dict) -> str:
    messages = log_record["messages"]

    instructions = instructions_text(log_record["system_prompt"])
    question = messages[0]["parts"][0]["content"]
    answer = messages[-1]["parts"][-1]["content"]

    log_simplified = simplify_log_messages(messages)
    log = json.dumps(log_simplified)

    return USER_PROMPT_FORMAT.format(
        instructions=instructions,
        question=question,
        answer=answer,
        log=log,
    )


async def evaluate_log_record(eval_agent: Agent, log_record: dict) -> EvaluationChecklist:
    result = await eval_agent.run(build_user_prompt(log_record), output_type=EvaluationChecklist)
    return result.output


# ----- Results -----


def to_rows(eval_results: list[tuple[dict, EvaluationChecklist]]) -> list[dict]:
    """One table row per answer: question, answer, total score and every check."""
    rows = []

    for log_record, eval_result in eval_results:
        messages = log_record["messages"]

        row = {
            "file": log_record["log_file"].name,
            "question": messages[0]["parts"][0]["content"],
            "answer": messages[-1]["parts"][-1]["content"],
            "total_score": eval_result.total_score,
        }

        checks = {}
        for c in eval_result.checklist:
            checks[c.check_name] = c.check_pass
            checks[f"{c.check_name}_justification"] = c.justification
        row.update(checks)

        rows.append(row)

    return rows


def save_results(df_evals: pd.DataFrame, eval_dir: Path = EVAL_DIR) -> tuple[Path, Path]:
    """Write the full table and the means of its numeric columns (scores and checks)."""
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    eval_dir.mkdir(parents=True, exist_ok=True)

    results_file = eval_dir / f"{current_time}.csv"
    summary_file = eval_dir / f"{current_time}_summary.csv"

    df_evals.to_csv(results_file, index=False)
    means = df_evals.mean(numeric_only=True)
    means.to_csv(summary_file, header=["mean"])

    return results_file, summary_file


async def run(args: argparse.Namespace) -> None:
    source = "manual" if args.manual else "ai-generated"  # same values eval-answers logs
    eval_set = load_eval_set(evaluation.ANSWERS_DIR, source=source)
    if not eval_set:
        print(f"No logs from {AGENT_NAME} with source '{source}' found in {evaluation.ANSWERS_DIR}/.")
        return

    eval_agent = create_eval_agent()
    eval_results = []

    for log_record in tqdm(eval_set):
        eval_result = await evaluate_log_record(eval_agent, log_record)
        eval_results.append((log_record, eval_result))

    df_evals = pd.DataFrame(to_rows(eval_results))
    results_file, summary_file = save_results(df_evals)

    print(df_evals.mean(numeric_only=True).to_string())
    print(f"\nResults: {results_file}\nSummary: {summary_file}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--manual", action="store_true", help="grade the answers to the hand-written questions instead"
    )
    asyncio.run(run(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
