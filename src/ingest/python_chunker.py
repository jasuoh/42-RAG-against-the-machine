"""Chunking of Python source code.

Provisional: uses LangChain's Python separators. To be replaced by an
ast-based chunker so that code and docs use distinct strategies.
"""

from langchain_text_splitters import Language

from src.ingest.splitting import make_splitter, split_to_chunks
from src.models import Chunk


def chunk_python(path: str, content: str, max_size: int) -> list[Chunk]:
    """Split a Python file on classes, functions, blank lines and lines.

    Args:
        path: The display path of the file.
        content: The whole file content.
        max_size: The maximum chunk length in characters.

    Returns:
        The chunks in file order.
    """
    splitter = make_splitter(Language.PYTHON, max_size)
    return split_to_chunks(splitter, path, content, "code", max_size)
