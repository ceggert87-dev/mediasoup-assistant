"""Manual evaluation of the search strategies against a fixed set of queries.

This is not an automated test: the results are printed so a human can judge
their quality. Run it with::

    uv run eval-search                  # hybrid search (default)
    uv run eval-search text vector      # one or more specific strategies
    uv run eval-search all
    uv run eval-search --refresh-docs   # download the docs again instead of using the cached copy

Observations so far (mediasoup docs):

* Text search: overall bad results, most likely because the queries are
  questions rather than keywords. Filler words return unwanted results and
  the changelog often creeps in. The relevant info is often there, but
  buried. Good when specific keywords are used, useless otherwise.
* Vector search: very bad with the generic ``all-MiniLM-L6-v2`` model, much
  better with a semantic QA model. Clean results for questions, but it e.g.
  did not find the changelog entry for the dropped Node 18 support.
* Hybrid search: contains the most relevant results, at the cost of also
  containing far more noise. Currently preferred to make sure no information is missing.
"""

import argparse
from collections.abc import Callable, Iterable

from app.data.cache import Cache
from app.data.data_loader import fetch_documentation_chunks
from app.data.search_tools import RepositorySearch

QUERIES = [
    "What types of RTCP packets are implemented?",
    "How can I run rust tests?",
    "What kind of options should I pass when fuzzing?",
    "How is fuzzing implemented in the library?",  # Expect incomplete information: No code is indexed
    "When was the support of Node 18 dropped?",
    "pass the following options",
    "Require Node >= 20",
]

STRATEGIES = ("text", "vector", "hybrid")


def run_queries(search_fn: Callable[[str], object], queries: Iterable[str]) -> None:
    """Run ``search_fn`` on each query and print the question/answer pairs."""
    for query in queries:
        print(f"Q: {query}\nA: {search_fn(query)}\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "strategies",
        nargs="*",
        choices=(*STRATEGIES, "all"),
        default=["hybrid"],
        help="search strategies to evaluate (default: hybrid)",
    )
    parser.add_argument("--owner", default="versatica")
    parser.add_argument("--repo", default="mediasoup")
    parser.add_argument("--branch", default="v3")
    parser.add_argument(
        "--refresh-docs", action="store_true", help="download the docs again instead of using the cached copy"
    )
    args = parser.parse_args(argv)

    strategies = STRATEGIES if "all" in args.strategies else args.strategies

    cache = Cache()
    chunks = fetch_documentation_chunks(args.owner, args.repo, args.branch, cache=cache, refresh=args.refresh_docs)
    search = RepositorySearch(chunks, cache=cache)

    for name in strategies:
        print(f"\n--- {name} search ---\n")
        run_queries(getattr(search, f"{name}_search"), QUERIES)


if __name__ == "__main__":
    main()
