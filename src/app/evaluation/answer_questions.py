"""Let the mediasoup agent answer evaluation questions and log its answers.

1. Generate realistic questions from the mediasoup docs with an LLM. They are saved
   to ``evaluations/questions.json`` and reused on later runs.
2. Let the real agent answer each question. Every answer is logged to ``logs/``
   with source ``ai-generated`` (or ``manual`` for the hand-written questions),
   ready to be graded with ``uv run eval-judge``.

Run it with::

    uv run eval-answers                  # generated questions
    uv run eval-answers --regenerate     # generate a new set of questions first
    uv run eval-answers --manual         # the hand-written questions below
    uv run eval-answers --limit 5        # only the first 5 questions
"""

import argparse
import asyncio

from tqdm import tqdm

from app.data.data_loader import read_repo_markdowns
from app.evaluation import EVAL_DIR
from app.evaluation.question_generator import QuestionGenerator
from app.mediasoup_agent import (
    REPO_BRANCH,
    REPO_NAME,
    REPO_OWNER,
    MediasoupAgent,
    load_mediasoup_search,
)

QUESTIONS_FILE = EVAL_DIR / "questions.json"

MANUAL_QUESTIONS = [
    "What types of RTCP packets are implemented?",
    "How can I run rust tests?",
    "What kind of options should I pass when fuzzing?",
    "How is fuzzing implemented in the library?",  # Would need code, ideally admitting it doesn't know (much)
    "When was the support of Node 18 dropped?",
    "Can I close a transport which has both producers and consumers active?",  # Ideally making a remark of possible issues
    "How do I increase the Rust version?",
    "Does mediasoup support APAL?",  # invented term, confident "no" or "wtf" expected
    "Was AI used for the mediasoup development?",  # Should notice this from existence of AGENTS.md
    "Is mediasoup using libsrtp?",  # Yes but with its own fork -> detail remarked by agent?
]


def load_documents() -> list[str]:
    """The full text of every Markdown file in the mediasoup repository."""
    return [doc["content"] for doc in read_repo_markdowns(REPO_OWNER, REPO_NAME, REPO_BRANCH)]


async def answer_questions(questions: list[str], source: str) -> None:
    """Let the agent answer each question; ``agent.ask`` logs every answer."""
    print("Loading mediasoup documentation...")
    agent = MediasoupAgent(load_mediasoup_search())

    for question in tqdm(questions):
        print(question)
        answer = await agent.ask(question, source=source)
        print(answer)
        print()


async def run(args: argparse.Namespace) -> None:
    if args.manual:
        questions, source = MANUAL_QUESTIONS, "manual"
    else:
        question_set = await QuestionGenerator().load_or_generate(
            QUESTIONS_FILE, load_documents, regenerate=args.regenerate
        )
        questions, source = question_set.questions, "ai-generated"

    if args.limit:
        questions = questions[: args.limit]

    await answer_questions(questions, source)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manual", action="store_true", help="answer the hand-written questions instead")
    parser.add_argument("--regenerate", action="store_true", help=f"replace {QUESTIONS_FILE} with new questions")
    parser.add_argument("--limit", type=int, help="answer only the first N questions")
    asyncio.run(run(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
