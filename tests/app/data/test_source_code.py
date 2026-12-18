"""Tests for ``app.data.source_code``.

The parsing uses the real tree-sitter grammars. Only keyword search and reading
are tested here, so the embedding model is never loaded.

Tests are grouped in one class per function or class under test. Test names
follow ``test_<scenario>_<expected_result>``.
"""

import pytest

from app.data.source_code import MAX_READ_LINES, SourceCode, split_identifiers, split_source_file

URL_PREFIX = "https://github.com/owner/repo/blob/main/"

# Each function body is 35 lines (~450 bytes): two don't fit in one 600-byte chunk.
BODY_LINES = 35
MAX_BYTES = 600


def _two_functions(signature: str, statement: str) -> str:
    """Source with functions ``first`` and ``second``; ``signature`` contains ``{name}``."""
    body = statement * BODY_LINES
    return "\n".join(f"{signature.format(name=name)}\n{body}}}\n" for name in ("first", "second"))


TWO_FUNCTIONS = {
    "lib.cpp": _two_functions("int {name}() {{", "  int a = 1;\n"),
    "lib.ts": _two_functions("function {name}(): number {{", "  const a = 1;\n"),
    "lib.rs": _two_functions("fn {name}() -> i32 {{", "    let a = 1;\n"),
}


def _header(chunk: dict) -> str:
    return chunk["section"].splitlines()[0]


def _first_code_line(chunk: dict) -> str:
    return chunk["section"].splitlines()[1]


class TestSplitSourceFile:
    @pytest.mark.parametrize("path", TWO_FUNCTIONS)
    def test_functions_too_big_together_return_one_chunk_each(self, path):
        chunks = split_source_file(path, TWO_FUNCTIONS[path], max_bytes=MAX_BYTES)

        assert ["first(" in _first_code_line(c) for c in chunks] == [True, False]
        assert ["second(" in _first_code_line(c) for c in chunks] == [False, True]
        second_start = BODY_LINES + 4  # signature, body, closing brace, blank line
        assert [(c["start_line"], c["end_line"]) for c in chunks] == [
            (1, BODY_LINES + 2),
            (second_start, second_start + BODY_LINES + 1),
        ]

    def test_methods_of_split_class_have_class_name_in_header(self):
        methods = TWO_FUNCTIONS["lib.ts"].replace("function ", "")
        source = f"export class Router {{\n{methods}}}\n"

        chunks = split_source_file("router.ts", source, max_bytes=MAX_BYTES)

        assert len(chunks) == 2
        assert all(_header(c).endswith(" · Router") for c in chunks)
        assert _first_code_line(chunks[0]) == "export class Router {"  # carried into the first method's chunk

    def test_header_starts_with_path_and_line_range(self):
        [chunk] = split_source_file("worker/src/a.cpp", "int main() { return 0; }\n")

        assert _header(chunk) == "worker/src/a.cpp:1-1"


class TestSplitIdentifiers:
    @pytest.mark.parametrize(
        ("identifier", "words"),
        [
            ("ActiveSpeakerObserver", "active speaker observer"),
            ("max_incoming_bitrate", "max incoming bitrate"),
            ("RTCPPacket", "rtcp packet"),
        ],
    )
    def test_identifier_keeps_itself_and_adds_its_words(self, identifier, words):
        result = split_identifiers(identifier)

        assert identifier.lower() in result.split()
        assert words in result


@pytest.fixture
def source_code() -> SourceCode:
    return SourceCode(
        {
            "speaker.cpp": "void ActiveSpeakerObserver::Update() {\n  Calculate();\n}\n",
            "nack.cpp": "void NackGenerator::ReceivePacket() {\n  AddToList();\n}\n",
            "long.ts": "\n".join(f"line {number}" for number in range(1, 301)),
        },
        url_prefix=URL_PREFIX,
    )


class TestSourceCode:
    def test_keyword_search_finds_words_inside_identifiers(self, source_code):
        [result, *_] = source_code.index.text_search("speaker observer")

        assert result["filename"] == "speaker.cpp"
        assert result["url"] == f"{URL_PREFIX}speaker.cpp#L1-L3"

    def test_read_returns_requested_lines_with_numbers(self, source_code):
        assert source_code.read("long.ts", 10, 12) == "10: line 10\n11: line 11\n12: line 12"

    def test_read_long_range_returns_at_most_max_lines(self, source_code):
        lines = source_code.read("long.ts", 50).splitlines()

        assert len(lines) == MAX_READ_LINES
        assert lines[0] == "50: line 50"

    @pytest.mark.parametrize(("path", "start_line"), [("missing.cpp", 1), ("long.ts", 301)])
    def test_read_unknown_file_or_line_raises_error(self, source_code, path, start_line):
        with pytest.raises(ValueError):
            source_code.read(path, start_line)
