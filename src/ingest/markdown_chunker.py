"""Chunking of Markdown documentation."""

from langchain_text_splitters import Language

from src.ingest.splitting import make_splitter, split_to_chunks
from src.models import Chunk


def chunk_markdown(path: str, content: str, max_size: int) -> list[Chunk]:
    """Split a Markdown file on headings, then paragraphs, lines and words.

    Args:
        path: The display path of the file.
        content: The whole file content.
        max_size: The maximum chunk length in characters.

    Returns:
        The chunks in file order.
    """
    splitter = make_splitter(Language.MARKDOWN, max_size)
    return split_to_chunks(splitter, path, content, "doc", max_size)
