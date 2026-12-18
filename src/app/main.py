"""Interactive command line chat with the mediasoup agent.

Run it with ``uv run console``. Type a question to get an answer; type ``stop``
or ``quit`` (or press Ctrl-D / Ctrl-C) to exit. The docs are cached in ``.cache/``;
``uv run console --refresh-docs`` downloads them again first.
"""

import argparse
import asyncio

from app.mediasoup_agent import (
    MediasoupAgent,
    load_mediasoup_search,
    load_mediasoup_source_code,
    refresh_mediasoup_docs,
)

EXIT_COMMANDS = {"stop", "quit"}


async def chat(refresh_docs: bool = False) -> None:
    if refresh_docs:
        print("Downloading the latest mediasoup documentation...")
        refresh_mediasoup_docs()
    print("Loading mediasoup documentation...")
    agent = MediasoupAgent(load_mediasoup_search(), source_code=load_mediasoup_source_code())
    print('Ask a question about mediasoup. Type "stop" or "quit" to exit.\n')

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in EXIT_COMMANDS:
            break

        answer = await agent.ask(question)
        print(f"\n{answer}\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--refresh-docs", action="store_true", help="download the docs again instead of using the cached copy"
    )
    args = parser.parse_args(argv)

    try:
        asyncio.run(chat(refresh_docs=args.refresh_docs))
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
