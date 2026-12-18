"""Search and read a repository's source code.

Files are split along their syntax tree (tree-sitter) instead of by line count:
small neighbouring definitions are grouped into one chunk, and definitions too
big for one chunk are split into their parts. Each chunk starts with a header
line holding its file, line range and enclosing definitions (namespace, class,
function), so the embedding model, which only reads the start of a chunk, sees
where the code lives.
"""

import re
from functools import cache, cached_property

import tree_sitter_cpp
import tree_sitter_rust
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from app.data.cache import Cache
from app.data.search_tools import RepositorySearch

# Trained partly on code search data, small and fast enough to embed a whole code base on CPU.
CODE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Upper bound for one chunk, in bytes of code (about 40 lines).
MAX_CHUNK_BYTES = 1500

# Smaller pieces (an ``export`` keyword, a doc comment, the closing lines of a split
# function) are joined with their neighbour instead of becoming chunks of their own.
MIN_CHUNK_BYTES = 300

# Most lines ``SourceCode.read`` returns at once, so one call can't flood the agent's context.
MAX_READ_LINES = 200

_GRAMMARS = {
    ".cpp": tree_sitter_cpp.language,
    ".cc": tree_sitter_cpp.language,
    ".hpp": tree_sitter_cpp.language,
    ".h": tree_sitter_cpp.language,
    ".ts": tree_sitter_typescript.language_typescript,
    ".rs": tree_sitter_rust.language,
}


def is_supported_source_file(path: str) -> bool:
    """True if ``split_source_file`` can parse the file (C/C++, TypeScript or Rust)."""
    return path.endswith(tuple(_GRAMMARS))


@cache
def _parser(extension: str) -> Parser:
    return Parser(Language(_GRAMMARS[extension]()))


def split_source_file(path: str, text: str, max_bytes: int = MAX_CHUNK_BYTES) -> list[dict]:
    """Split one source file into chunks of whole definitions.

    Args:
        path: The file's path in the repository; its extension selects the language.
        text: The file's content.
        max_bytes: Chunks are kept below this size, unless a single node
            without children (e.g. a long string) is bigger.

    Returns:
        One dict per chunk with ``filename``, ``start_line`` and ``end_line``
        (1-based, inclusive) and ``section``: the header line plus the code.
    """
    if not is_supported_source_file(path):
        raise ValueError(f"Unsupported source file: {path}")

    source = text.encode()
    root = _parser(path[path.rindex("."):]).parse(source).root_node
    chunks = []
    for nodes, context in _merge_small_groups(_group_nodes([root], [], max_bytes)):
        code = source[nodes[0].start_byte:nodes[-1].end_byte].decode(errors="ignore")
        if not any(char.isalpha() for char in code):  # e.g. a lone closing brace
            continue
        start_line = nodes[0].start_point.row + 1
        end = nodes[-1].end_point  # (row, column) just after the last character, 0-based
        # A node ending with its line's newline ends at column 0 of the next row.
        end_line = max(start_line, end.row + 1 if end.column else end.row)
        # The line range also keeps headers unique, which hybrid search relies on
        # to tell chunks apart (it compares the start of each chunk).
        header = f"{path}:{start_line}-{end_line}" + (f" · {' > '.join(context)}" if context else "")
        chunks.append({
            "filename": path,
            "start_line": start_line,
            "end_line": end_line,
            "section": f"{header}\n{code}",
        })
    return chunks


def _group_nodes(nodes: list[Node], context: list[str], max_bytes: int, carried: list[Node] | None = None):
    """Yield ``(nodes, context)`` groups of neighbouring nodes that together fit in ``max_bytes``.

    A node too big to fit on its own is replaced by its children, with its name
    (if it has one) added to the context. A small group collected before it is
    carried into its first group, so e.g. an ``export`` keyword or a doc comment
    stays with the definition it belongs to.
    """
    group: list[Node] = carried or []
    for node in nodes:
        too_big = node.end_byte - node.start_byte > max_bytes
        if too_big and node.child_count:
            if group and _size(group) >= MIN_CHUNK_BYTES:
                yield group, context
                group = []
            name = _definition_name(node)
            inner_context = context + [name] if name and context[-1:] != [name] else context
            yield from _group_nodes(node.children, inner_context, max_bytes, carried=group)
            group = []
        elif group and node.end_byte - group[0].start_byte > max_bytes:
            yield group, context
            group = [node]
        else:
            group.append(node)
    if group:
        yield group, context


def _merge_small_groups(groups):
    """Join each group smaller than ``MIN_CHUNK_BYTES`` with the group before it (keeping that one's context)."""
    previous = None
    for nodes, context in groups:
        if previous is not None and _size(nodes) < MIN_CHUNK_BYTES:
            previous = (previous[0] + nodes, previous[1])
            continue
        if previous is not None:
            yield previous
        previous = (nodes, context)
    if previous is not None:
        yield previous


def _size(nodes: list[Node]) -> int:
    return nodes[-1].end_byte - nodes[0].start_byte


def _definition_name(node: Node) -> str | None:
    """The name of a namespace, class, function, ... node, e.g. ``Transport::Close``; ``None`` for other nodes."""
    if node.type.startswith("preproc_"):  # C/C++ include guards and #ifdefs say nothing about the code
        return None
    declarator =node.child_by_field_name("declarator")  # C/C++ functions: unwrap pointer/function declarators
    if declarator is not None:
        if declarator.child_by_field_name("declarator") is not None:
            return _definition_name(declarator)
        return declarator.text.decode()
    name = node.child_by_field_name("name")
    if name is not None:
        return name.text.decode()
    declaration = node.child_by_field_name("declaration")  # TypeScript: export <declaration>
    if declaration is not None:
        return _definition_name(declaration)
    if node.type == "impl_item":  # Rust: impl <type>
        return node.child_by_field_name("type").text.decode()
    return None


def split_identifiers(text: str) -> str:
    """Lowercase ``text`` and add the words inside code identifiers, so keyword search finds them.

    ``ActiveSpeakerObserver`` also yields ``active speaker observer`` and
    ``max_bitrate`` also yields ``max bitrate``; the whole identifier is kept too.
    """
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|_", " ", text)
    return f"{text} {words}".lower()


class SourceCode:
    """Search and read the source files of a repository.

    The search index is built on first use, so loading the code costs
    little until the agent actually needs it.

    Args:
        files: The source files, as ``{path in the repository: content}``.
        url_prefix: Prepended to a path (plus ``#L<start>-L<end>``) to link to
            the code, e.g. ``"https://github.com/<owner>/<repo>/blob/<branch>/"``.
        model_name: Embedding model for the vector search.
        cache: Optional cache for the chunk embeddings.
    """

    def __init__(
        self,
        files: dict[str, str],
        url_prefix: str,
        model_name: str = CODE_MODEL_NAME,
        cache: Cache | None = None,
    ):
        self.files = files
        self.url_prefix = url_prefix
        self.model_name = model_name
        self.cache = cache

    @cached_property
    def index(self) -> RepositorySearch:
        """Keyword and vector index over all chunks of all files."""
        chunks = []
        for path, text in self.files.items():
            for chunk in split_source_file(path, text):
                chunk["url"] = f"{self.url_prefix}{path}#L{chunk['start_line']}-L{chunk['end_line']}"
                chunks.append(chunk)
        return RepositorySearch(
            chunks,
            model_name=self.model_name,
            cache=self.cache,
            vectorizer_params={"preprocessor": split_identifiers},
        )

    def search(self, query: str) -> list[dict]:
        """Hybrid (keyword + semantic) search; each result has ``filename``, line range, ``url`` and ``section``."""
        return self.index.hybrid_search(query)

    def read(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Lines ``start_line`` to ``end_line`` (1-based, inclusive) of a file, each prefixed with its number.

        At most ``MAX_READ_LINES`` lines are returned; ask again from the last one to read on.

        Raises:
            ValueError: If the file or the start line doesn't exist.
        """
        if path not in self.files:
            raise ValueError(f"Unknown file '{path}'. Use a path from a search result, e.g. 'worker/src/RTC/Router.cpp'.")
        lines = self.files[path].splitlines()
        if not 1 <= start_line <= len(lines):
            raise ValueError(f"'{path}' has {len(lines)} lines; start_line {start_line} is out of range.")

        last = min(end_line or len(lines), len(lines), start_line + MAX_READ_LINES - 1)
        return "\n".join(f"{number}: {lines[number - 1]}" for number in range(start_line, last + 1))
