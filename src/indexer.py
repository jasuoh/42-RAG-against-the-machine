"""Building the index: files -> chunks -> BM25."""

from pathlib import Path
from typing import Callable

import bm25s
import numpy as np
from tqdm import tqdm

from src.config import (BM25_DIR, CHUNKS_FILE, EMBED_MODEL, EMBEDDINGS_FILE,
                        META_FILE, QUERY_CACHE_FILE)
from src.ingest.loader import FileKind, find_files, read_files
from src.ingest.markdown_chunker import chunk_markdown
from src.ingest.python_chunker import chunk_python
from src.io_utils import RagError, save_model
from src.models import Chunk, IndexMeta
from src.retrieval.embedder import embed as embed_texts
from src.retrieval.embedder import load_embedder
from src.retrieval.tokenizer import tokenize

CHUNKERS: dict[FileKind, Callable[[str, str, int], list[Chunk]]] = {
    "code": chunk_python,
    "doc": chunk_markdown,
}


def chunk_corpus(raw_dir: str | Path,
                 max_chunk_size: int) -> tuple[list[Chunk], IndexMeta]:
    """Chunk every file of the corpus.

    Args:
        raw_dir: Root directory of the corpus.
        max_chunk_size: Max chunk length in characters.

    Returns:
        All chunks and the index info.
    """
    files = find_files(raw_dir)
    if not files:
        raise RagError(f"No .py or .md files found in {raw_dir}")
    chunks = []
    skipped = []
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
    """Save the chunks as JSON Lines.

    Args:
        chunks: Chunks to save.
        index_dir: Existing index directory.
    """
    target = index_dir / CHUNKS_FILE
    try:
        with target.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(chunk.model_dump_json() + "\n")
    except OSError as exc:
        raise RagError(f"Cannot write {target}: {exc}") from exc


def build_index(raw_dir: str | Path, index_dir: str | Path,
                max_chunk_size: int, embed: bool = True) -> IndexMeta:
    """Chunk the corpus, build the BM25 index and save it.

    Args:
        raw_dir: Root directory of the corpus.
        index_dir: Where the index is saved.
        max_chunk_size: Max chunk length in characters.
        embed: Also build the semantic (embedding) index.

    Returns:
        The index info.
    """
    chunks, meta = chunk_corpus(raw_dir, max_chunk_size)
    print(f"Tokenizing {len(chunks)} chunks...")
    # the path is indexed too, it often names the topic (docs/features/lora.md)
    texts = [f"{chunk.file_path}\n{chunk.text}" for chunk in chunks]
    corpus_tokens = tokenize(texts)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=True)

    vectors = None
    if embed:
        print(f"Embedding {len(chunks)} chunks with {EMBED_MODEL}...")
        try:
            vectors = embed_texts(load_embedder(EMBED_MODEL), texts,
                                  show_progress=True)
            meta.embed_model = EMBED_MODEL
        except RagError as exc:
            # the semantic index is a bonus, BM25 alone is still usable
            print(f"Warning: {exc}. Continuing without embeddings.")

    # document i in the BM25 index is line i in chunks.jsonl
    # and row i in embeddings.npy
    out = Path(index_dir)
    try:
        out.mkdir(parents=True, exist_ok=True)
        retriever.save(str(out / BM25_DIR), show_progress=False)
        embeddings_path = out / EMBEDDINGS_FILE
        if vectors is not None:
            np.save(embeddings_path, vectors)
        else:
            # an old file would not match the new chunks
            embeddings_path.unlink(missing_ok=True)
        # cached results point to the old chunk ids
        (out / QUERY_CACHE_FILE).unlink(missing_ok=True)
    except OSError as exc:
        raise RagError(f"Cannot write the index to {out}: {exc}") from exc
    save_chunks(chunks, out)
    save_model(meta, out, META_FILE)
    return meta
