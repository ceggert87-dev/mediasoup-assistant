"""
Utilities to load data from a github repository and fetch the documentation.
"""

import requests
import zipfile
import io
import frontmatter
import re

from app.data.cache import Cache


def repo_cache_key(repo_owner, repo_name, branch):
    """Name of the cached zip of a repository branch (branch names may contain ``/``)."""
    return f"{repo_owner}-{repo_name}-{branch}.zip".replace("/", "_")


def download_repo_zip(repo_owner, repo_name, branch="main", cache: Cache | None = None, refresh=False):
    """
    Download a GitHub repository branch as a zip file.

    Args:
        repo_owner: GitHub username or organization
        repo_name: Repository name
        branch: The name of the branch to use
        cache: If given, the zip is stored there and later calls read it from
            disk instead of downloading it again.
        refresh: Download again even if the zip is cached, replacing the cached copy.

    Returns:
        The zip file's content
    """
    def download():
        prefix = 'https://codeload.github.com'
        url = f'{prefix}/{repo_owner}/{repo_name}/zip/refs/heads/{branch}'
        resp = requests.get(url)

        if resp.status_code != 200:
            raise Exception(f"Failed to download repository: {resp.status_code}")
        return resp.content

    if cache is None:
        return download()
    return cache.get_or_create(repo_cache_key(repo_owner, repo_name, branch), download, refresh=refresh)


def read_repo_markdowns(repo_owner, repo_name, branch="main", cache: Cache | None = None, refresh=False):
    """
    Download and parse all markdown files from a GitHub repository.

    Args:
        repo_owner: GitHub username or organization
        repo_name: Repository name
        branch: The name of the branch to use
        cache: Optional cache for the downloaded zip, see ``download_repo_zip``
        refresh: Download again even if the zip is cached

    Returns:
        List of dictionaries containing file content and metadata
    """
    zip_content = download_repo_zip(repo_owner, repo_name, branch, cache=cache, refresh=refresh)

    repository_data = []
    zf = zipfile.ZipFile(io.BytesIO(zip_content))

    for file_info in zf.infolist():
        filename = file_info.filename
        filename_lower = filename.lower()

        if not (filename_lower.endswith('.md')
            or filename_lower.endswith('.mdx')):
            continue

        try:
            with zf.open(file_info) as f_in:
                content = f_in.read().decode('utf-8', errors='ignore')
                post = frontmatter.loads(content)
                data = post.to_dict()
                data['filename'] = filename
                repository_data.append(data)
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            continue

    zf.close()
    return repository_data

# Taken from the AI Shipping Labs course, adjusted for more stable fallbacks
def _split_markdown_by_level(text, level=2, min_level=1):
    """
    Split Markdown text by header level. If no headers of `level` exist,
    fall back to the next shallower level, down to `min_level`.
    If no headers are found at all, return the whole text as one section.
    """
    for lvl in range(level, min_level - 1, -1):
        pattern = re.compile(rf'^(#{{{lvl}}} )(.+)$', re.MULTILINE)
        parts = pattern.split(text)

        if len(parts) == 1:   # no match at this level, try a shallower one
            continue

        sections = []

        # Text before the first header
        preamble = parts[0].strip()
        if preamble:
            sections.append(preamble)

        for i in range(1, len(parts), 3):
            header = (parts[i] + parts[i + 1]).strip()
            content = parts[i + 2].strip() if i + 2 < len(parts) else ""
            sections.append(f"{header}\n\n{content}" if content else header)

        return sections

    # No headers at any level: keep the file as a single section
    stripped = text.strip()
    return [stripped] if stripped else []

def fetch_documentation_chunks(repo_owner, repo_name, branch="main", cache: Cache | None = None, refresh=False):
    """
    Download and parse all Markdown files from a GitHub repository, returning them in separated chunks for easy access.
    :param repo_owner: Owner of the GitHub repository, e.g. "versatica"
    :param repo_name: Project of interest, e.g. "mediasoup"
    :param branch: The branch to fetch, e.g. "main"
    :param cache: Optional cache for the downloaded zip, see ``download_repo_zip``
    :param refresh: Download again even if the zip is cached
    :return: The documentation of the repository, separated into chunks including meta information
    like 'filename' and the content in 'section'.
    """
    docs = read_repo_markdowns(repo_owner, repo_name, branch, cache=cache, refresh=refresh)

    chunks = []
    for doc in docs:
        doc_copy = doc.copy()
        doc_content = doc_copy.pop('content')
        sections = _split_markdown_by_level(doc_content, level=3)
        for section in sections:
            section_doc = doc_copy.copy()
            section_doc['section'] = section
            chunks.append(section_doc)

    return chunks
