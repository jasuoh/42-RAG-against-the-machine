"""Turning LangChain splits into Chunk objects."""

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from src.ingest.loader import FileKind
from src.models import Chunk

OVERLAP_RATIO = 0.1


def make_splitter(language: Language,
                  max_size: int) -> RecursiveCharacterTextSplitter:
    """Create a recursive splitter for a language.

    Args:
        language: Language whose separators are used.
        max_size: Max chunk length in characters.

    Returns:
        The splitter.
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
    """Split a file into chunks with correct character spans.

    Args:
        splitter: Splitter from make_splitter.
        path: Path of the file.
        content: Content of the file.
        kind: "code" or "doc".
        max_size: Max chunk length in characters.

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
        # start_index comes from str.find, so check it really matches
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
