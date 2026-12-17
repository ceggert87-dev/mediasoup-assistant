"""Interactive command line chat with the mediasoup agent.

Run it with ``uv run console``. Type a question to get an answer; type ``stop``
or ``quit`` (or press Ctrl-D / Ctrl-C) to exit.
"""

import asyncio

from app.mediasoup_agent import MediasoupAgent, load_mediasoup_search

EXIT_COMMANDS = {"stop", "quit"}


async def chat() -> None:
    print("Loading mediasoup documentation...")
    search = load_mediasoup_search()
    agent = MediasoupAgent(search)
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


def main() -> None:
    try:
        asyncio.run(chat())
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
