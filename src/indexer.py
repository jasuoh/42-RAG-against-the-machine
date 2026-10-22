"""Building the index: corpus files -> chunks -> BM25."""

from pathlib import Path
from typing import Callable, Dict

import bm25s
from tqdm import tqdm

from src.ingest.loader import FileKind, find_files, read_files
from src.ingest.markdown_chunker import chunk_markdown
from src.ingest.python_chunker import chunk_python
from src.io_utils import RagError, save_model
from src.models import Chunk, IndexMeta
from src.retrieval.tokenizer import tokenize

CHUNKS_FILE = "chunks.jsonl"
META_FILE = "meta.json"
BM25_DIR = "bm25"

CHUNKERS: Dict[FileKind, Callable[[str, str, int], list[Chunk]]] = {
    "code": chunk_python,
    "doc": chunk_markdown,
}


def chunk_corpus(raw_dir: str | Path,
                 max_chunk_size: int) -> tuple[list[Chunk], IndexMeta]:
    """Chunk every supported file of the corpus.

    Args:
        raw_dir: The root directory of the corpus.
        max_chunk_size: The maximum chunk length in characters.

    Returns:
        All chunks in a stable order, and a summary of the run.

    Raises:
        RagError: If raw_dir is missing or contains no usable file.
    """
    files = find_files(raw_dir)
    if not files:
        raise RagError(f"No .py or .md files found in {raw_dir}")
    chunks: list[Chunk] = []
    skipped: list[str] = []
    for path, kind, content in tqdm(read_files(files), total=len(files),
                                    desc="Chunking", unit="file"):
        if content is None:
            skipped.append(path)
            continue
        chunks.extend(CHUNKERS[kind](path, content, max_chunk_size))
    if not chunks:
        raise RagError(f"No text could be extracted from {raw_dir}")
    meta = IndexMeta(
        max_chunk_size=max_chunk_size,
        num_files=len(files) - len(skipped),
        num_chunks=len(chunks),
        skipped_files=skipped,
    )
    return chunks, meta


def save_chunks(chunks: list[Chunk], index_dir: Path) -> None:
    """Write the chunks as JSON Lines, in the order of the BM25 index.

    Args:
        chunks: The chunks to save.
        index_dir: The index directory, which must exist.

    Raises:
        RagError: If the file cannot be written.
    """
    target = index_dir / CHUNKS_FILE
    try:
        with target.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(chunk.model_dump_json() + "\n")
    except OSError as exc:
        raise RagError(f"Cannot write {target}: {exc}") from exc


def build_index(raw_dir: str | Path, index_dir: str | Path,
                max_chunk_size: int) -> IndexMeta:
    """Chunk the corpus, build the BM25 index and save everything.

    Position i in the BM25 index is chunk i in chunks.jsonl, which is
    how search maps scores back to file spans.

    Args:
        raw_dir: The root directory of the corpus.
        index_dir: Where to save the index.
        max_chunk_size: The maximum chunk length in characters.

    Returns:
        A summary of the index.

    Raises:
        RagError: If the corpus is unusable or the index cannot be saved.
    """
    chunks, meta = chunk_corpus(raw_dir, max_chunk_size)
    print(f"Tokenizing {len(chunks)} chunks...")
    corpus_tokens = tokenize([chunk.text for chunk in chunks])
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=True)

    out = Path(index_dir)
    try:
        out.mkdir(parents=True, exist_ok=True)
        retriever.save(str(out / BM25_DIR), show_progress=False)
    except OSError as exc:
        raise RagError(f"Cannot write the index to {out}: {exc}") from exc
    save_chunks(chunks, out)
    save_model(meta, out, META_FILE)
    return meta
