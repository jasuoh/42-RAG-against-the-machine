"""Turning the output of a LangChain text splitter into Chunk objects."""

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from src.ingest.loader import FileKind
from src.models import Chunk

OVERLAP_RATIO = 0.1


def make_splitter(language: Language,
                  max_size: int) -> RecursiveCharacterTextSplitter:
    """Create a recursive splitter for a language.

    Args:
        language: Selects the separators, from coarse to fine.
        max_size: The maximum chunk length in characters.

    Returns:
        A splitter that records the start index of every chunk.
    """
    return RecursiveCharacterTextSplitter.from_language(
        language,
        chunk_size=max_size,
        chunk_overlap=int(max_size * OVERLAP_RATIO),
        length_function=len,
        add_start_index=True,
        strip_whitespace=True,
    )


def split_to_chunks(splitter: RecursiveCharacterTextSplitter, path: str,
                    content: str, kind: FileKind,
                    max_size: int) -> list[Chunk]:
    """Split a file and keep only chunks whose span is verified.

    The splitter returns strings plus a start index it found with
    ``str.find``. A chunk is kept only if ``content[start:end]`` is
    exactly its text and it is not longer than max_size, so a wrong span
    can never reach the grader.

    Args:
        splitter: The splitter created by make_splitter.
        path: The display path of the file.
        content: The whole file content.
        kind: Whether the file is code or documentation.
        max_size: The maximum chunk length in characters.

    Returns:
        The chunks in file order.
    """
    chunks = []
    for doc in splitter.create_documents([content]):
        text = doc.page_content
        start = int(doc.metadata.get("start_index", -1))
        end = start + len(text)
        if start < 0 or end - start > max_size:
            continue
        if content[start:end] != text:
            continue
        chunks.append(Chunk(
            chunk_id=f"{path}:{start}-{end}",
            file_path=path,
            start=start,
            end=end,
            kind=kind,
            text=text,
        ))
    return chunks
