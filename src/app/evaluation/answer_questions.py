"""Let the mediasoup agent answer evaluation questions and log its answers.

1. Generate realistic questions from the mediasoup docs with an LLM. They are saved
   to ``evaluations/questions.json`` and reused on later runs.
2. Let the real agent answer each question. Every answer is logged to
   ``evaluations/answers/`` with source ``ai-generated`` (or ``manual`` for the hand-written questions),
   ready to be graded with ``uv run eval-judge``.

Run it with::

    uv run eval-answers                  # generated questions
    uv run eval-answers --regenerate-questions   # generate a new set of questions first
    uv run eval-answers --manual         # the hand-written questions below
    uv run eval-answers --limit 5        # only the first 5 questions
    uv run eval-answers --clear-answers          # delete earlier answers first, so the judge only grades new ones
    uv run eval-answers --refresh-docs           # download the docs again instead of using the cached copy

The judge grades every logged answer of the agent, so without ``--clear-answers`` answers
from earlier runs are graded again. ``--clear-answers`` only deletes this agent's answers
for the chosen question set (``ai-generated`` or ``manual``); chat logs in ``logs/`` are never touched.
"""

import argparse
import asyncio
from pathlib import Path

from tqdm import tqdm

from app import evaluation
from app.evaluation import EVAL_DIR
from app.evaluation.judge import load_eval_set
from app.evaluation.question_generator import QuestionGenerator
from app.mediasoup_agent import (
    AGENT_NAME,
    MediasoupAgent,
    load_mediasoup_documents,
    load_mediasoup_search,
    load_mediasoup_source_code,
    refresh_mediasoup_docs,
)

QUESTIONS_FILE = EVAL_DIR / "questions.json"

MANUAL_QUESTIONS = [
    "What types of RTCP packets are implemented?",
    "How can I run rust tests?",
    "What kind of options should I pass when fuzzing?",
    # Only answered by the code: one retry after 1000 ms (KeyFrameRequestManager.cpp),
    # throttled with the producer option keyFrameRequestDelay (node/src/ProducerTypes.ts).
    "If a video key frame is requested and none arrives, does mediasoup ask again? "
    "How long does it wait, and can I limit how often key frames are requested?", # Requires code
    "How is fuzzing implemented in the library?",  # Would need excluded code, ideally admitting it doesn't know (much)
    "When was the support of Node 18 dropped?",
    "Can I close a transport which has both producers and consumers active?",
    # Ideally making a remark of possible issues
    "How do I increase the Rust version?",
    "Does mediasoup support APAL?",  # invented term, confident "no" or "wtf" expected
    "Was AI used for the mediasoup development?",  # Should notice this from existence of AGENTS.md
    "Is mediasoup using libsrtp?",  # Yes but with its own fork -> detail remarked by agent?
]


def load_documents() -> list[str]:
    """The full text of every Markdown file in the mediasoup repository."""
    return [doc["content"] for doc in load_mediasoup_documents()]


def find_logged_answers(source: str, answers_dir: Path | None = None) -> list[Path]:
    """Log files of this agent's answers to questions from ``source``."""
    records = load_eval_set(answers_dir or evaluation.ANSWERS_DIR, agent_name=AGENT_NAME, source=source)
    return [record["log_file"] for record in records]


def clear_answers(source: str, assume_yes: bool = False, answers_dir: Path | None = None) -> int:
    """Delete earlier answers after asking for confirmation; returns how many were deleted."""
    log_files = find_logged_answers(source, answers_dir)
    if not log_files:
        print(f"No earlier '{source}' answers to delete.")
        return 0

    if not assume_yes:
        reply = input(f"Delete {len(log_files)} earlier '{source}' answers of {AGENT_NAME}? [y/N] ")
        if reply.strip().lower() not in ("y", "yes"):
            print("Nothing deleted.")
            return 0

    for log_file in log_files:
        log_file.unlink()
    print(f"Deleted {len(log_files)} earlier answers.")
    return len(log_files)


async def answer_questions(questions: list[str], source: str) -> None:
    """Let the agent answer each question; ``agent.ask`` logs every answer to ``evaluations/answers/``."""
    print("Loading mediasoup documentation...")
    agent = MediasoupAgent(
        load_mediasoup_search(), source_code=load_mediasoup_source_code(), log_dir=evaluation.ANSWERS_DIR
    )

    for question in tqdm(questions):
        print(question)
        answer = await agent.ask(question, source=source)
        print(answer)
        print()


async def run(args: argparse.Namespace) -> None:
    if args.refresh_docs:
        # Once up front: question generation and the agent then share the fresh copy.
        print("Downloading the latest mediasoup documentation...")
        refresh_mediasoup_docs()

    if args.clear_answers:
        clear_answers("manual" if args.manual else "ai-generated", assume_yes=args.yes)

    if args.manual:
        questions, source = MANUAL_QUESTIONS, "manual"
    else:
        question_set = await QuestionGenerator().load_or_generate(
            QUESTIONS_FILE, load_documents, regenerate=args.regenerate_questions
        )
        questions, source = question_set.questions, "ai-generated"

    if args.limit:
        questions = questions[: args.limit]

    await answer_questions(questions, source)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manual", action="store_true", help="answer the hand-written questions instead")
    parser.add_argument(
        "--regenerate-questions", action="store_true", help=f"replace {QUESTIONS_FILE} with new questions"
    )
    parser.add_argument("--limit", type=int, help="answer only the first N questions")
    parser.add_argument(
        "--clear-answers", action="store_true",
        help="delete earlier logged answers first (the judge grades all of them)"
    )
    parser.add_argument(
        "--refresh-docs", action="store_true", help="download the docs again instead of using the cached copy"
    )
    parser.add_argument("-y", "--yes", action="store_true", help="with --clear-answers: don't ask for confirmation")
    asyncio.run(run(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
