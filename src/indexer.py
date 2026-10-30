"""Building the index: files -> chunks -> BM25 and embeddings.

The index is incremental: only new or changed files are chunked and
embedded again, the other files keep their chunks and vectors.
"""

import hashlib
from dataclasses import dataclass, field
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
from src.io_utils import RagError, load_model, save_model
from src.models import Chunk, IndexMeta
from src.retrieval.embedder import embed as embed_texts
from src.retrieval.embedder import load_embedder
from src.retrieval.retriever import load_chunks, load_embeddings
from src.retrieval.tokenizer import tokenize

CHUNKERS: dict[FileKind, Callable[[str, str, int], list[Chunk]]] = {
    "code": chunk_python,
    "doc": chunk_markdown,
}


@dataclass
class PreviousIndex:
    """Index saved by an earlier run, reused for unchanged files."""

    meta: IndexMeta
    chunks: list[Chunk]
    # None when it has no embeddings of the current model
    embeddings: np.ndarray | None
    # file path -> ids of its chunks in chunks
    file_chunks: dict[str, list[int]]


@dataclass
class IndexChanges:
    """What an index run did, for the CLI output."""

    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    reused: int = 0
    embedded: int = 0
    up_to_date: bool = False


def file_hash(content: str) -> str:
    """Return the sha256 of a file content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_previous(index_dir: Path,
                  max_chunk_size: int) -> PreviousIndex | None:
    """Load the existing index if it can be reused.

    Args:
        index_dir: Index directory.
        max_chunk_size: Chunk size of the new index.

    Returns:
        The previous index, or None if there is none or it doesn't fit.
    """
    meta_path = index_dir / META_FILE
    if not meta_path.is_file():
        return None
    try:
        meta = load_model(meta_path, IndexMeta)
        # other chunk sizes give other chunks, nothing can be reused
        if meta.max_chunk_size != max_chunk_size or not meta.file_hashes:
            return None
        chunks = load_chunks(index_dir / CHUNKS_FILE)
        if len(chunks) != meta.num_chunks:
            return None
        embeddings = None
        embeddings_path = index_dir / EMBEDDINGS_FILE
        if meta.embed_model == EMBED_MODEL and embeddings_path.is_file():
            embeddings = load_embeddings(embeddings_path, len(chunks))
    except RagError as exc:
        print(f"Warning: old index not reusable ({exc}), full rebuild.")
        return None
    file_chunks: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        file_chunks.setdefault(chunk.file_path, []).append(i)
    return PreviousIndex(meta, chunks, embeddings, file_chunks)


def chunk_corpus(raw_dir: str | Path, max_chunk_size: int,
                 previous: PreviousIndex | None
                 ) -> tuple[list[Chunk], list[int | None], IndexMeta,
                            IndexChanges]:
    """Chunk the new and changed files, reuse the chunks of the others.

    Args:
        raw_dir: Root directory of the corpus.
        max_chunk_size: Max chunk length in characters.
        previous: Earlier index, None for a full rebuild.

    Returns:
        All chunks, for each chunk its id in the previous index (None
        if it is new), the index info and what changed.
    """
    files = find_files(raw_dir)
    if not files:
        raise RagError(f"No .py or .md files found in {raw_dir}")
    chunks: list[Chunk] = []
    old_ids: list[int | None] = []
    skipped = []
    hashes = {}
    changes = IndexChanges()
    for path, kind, content in tqdm(read_files(files), total=len(files),
                                    desc="Chunking", unit="file"):
        if content is None:
            skipped.append(path)
            continue
        hashes[path] = file_hash(content)
        if previous and previous.meta.file_hashes.get(path) == hashes[path]:
            ids = previous.file_chunks.get(path, [])
            chunks.extend(previous.chunks[i] for i in ids)
            old_ids.extend(ids)
            changes.reused += 1
            continue
        new = CHUNKERS[kind](path, content, max_chunk_size)
        chunks.extend(new)
        old_ids.extend([None] * len(new))
        changes.changed.append(path)
    if not chunks:
        raise RagError(f"No text could be extracted from {raw_dir}")
    if previous:
        changes.removed = sorted(set(previous.meta.file_hashes) - set(hashes))
    meta = IndexMeta(
        max_chunk_size=max_chunk_size,
        num_files=len(hashes),
        num_chunks=len(chunks),
        skipped_files=skipped,
        file_hashes=hashes,
    )
    return chunks, old_ids, meta, changes


def embed_chunks(texts: list[str], old_ids: list[int | None],
                 old_vectors: np.ndarray | None) -> tuple[np.ndarray, int]:
    """Embed the new chunks, copy the vectors of the reused ones.

    Args:
        texts: Indexed text of every chunk.
        old_ids: Id of each chunk in the previous index, None if new.
        old_vectors: Embeddings of the previous index, if usable.

    Returns:
        The embedding matrix (row i is chunk i) and how many chunks
        were embedded.
    """
    if old_vectors is None:
        old_ids = [None] * len(texts)
    todo = [i for i, old in enumerate(old_ids) if old is None]
    kept = [(i, old) for i, old in enumerate(old_ids) if old is not None]
    if not todo and old_vectors is not None:
        return old_vectors[[old for _, old in kept]], 0
    print(f"Embedding {len(todo)} chunks with {EMBED_MODEL}...")
    new_vectors = embed_texts(load_embedder(EMBED_MODEL),
                              [texts[i] for i in todo], show_progress=True)
    vectors = np.zeros((len(texts), new_vectors.shape[1]), dtype=np.float32)
    vectors[todo] = new_vectors
    if kept and old_vectors is not None:
        vectors[[i for i, _ in kept]] = old_vectors[[old for _, old in kept]]
    return vectors, len(todo)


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
                max_chunk_size: int, embed: bool = True,
                full: bool = False) -> tuple[IndexMeta, IndexChanges]:
    """Chunk the corpus, build the BM25 and embedding indexes, save them.

    Unchanged files keep their chunks and vectors from the previous
    index. BM25 is always rebuilt: its IDF depends on every chunk, and
    it only takes seconds.

    Args:
        raw_dir: Root directory of the corpus.
        index_dir: Where the index is saved.
        max_chunk_size: Max chunk length in characters.
        embed: Also build the semantic (embedding) index.
        full: Ignore the previous index and rebuild everything.

    Returns:
        The index info and what changed.
    """
    out = Path(index_dir)
    previous = None if full else load_previous(out, max_chunk_size)
    chunks, old_ids, meta, changes = chunk_corpus(raw_dir, max_chunk_size,
                                                  previous)
    wanted_model = EMBED_MODEL if embed else None
    if (previous is not None and not changes.changed and not changes.removed
            and previous.meta.embed_model == wanted_model
            and previous.meta.skipped_files == meta.skipped_files):
        # nothing to do, the query cache stays valid too
        changes.up_to_date = True
        return previous.meta, changes

    print(f"Tokenizing {len(chunks)} chunks...")
    # the path is indexed too, it often names the topic (docs/features/lora.md)
    texts = [f"{chunk.file_path}\n{chunk.text}" for chunk in chunks]
    corpus_tokens = tokenize(texts)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=True)

    vectors = None
    if embed:
        old_vectors = previous.embeddings if previous else None
        try:
            vectors, changes.embedded = embed_chunks(texts, old_ids,
                                                     old_vectors)
            meta.embed_model = EMBED_MODEL
        except RagError as exc:
            # the semantic index is a bonus, BM25 alone is still usable
            print(f"Warning: {exc}. Continuing without embeddings.")

    # document i in the BM25 index is line i in chunks.jsonl
    # and row i in embeddings.npy
    try:
        out.mkdir(parents=True, exist_ok=True)
        # written again last: if index is stopped halfway, the old hashes
        # don't describe the new files and the next run rebuilds fully
        (out / META_FILE).unlink(missing_ok=True)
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
    return meta, changes
