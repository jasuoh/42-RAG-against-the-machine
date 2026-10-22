"""Searching the saved BM25 index."""

from pathlib import Path
from typing import List

import bm25s

from src.config import BM25_DIR, CHUNKS_FILE
from src.io_utils import RagError
from src.models import Chunk, MinimalSource
from src.retrieval.tokenizer import tokenize


def load_chunks(path: Path) -> List[Chunk]:
    """Read the chunks saved by the indexer.

    Args:
        path: The chunks.jsonl file.

    Returns:
        The chunks, in the order of the BM25 index.

    Raises:
        RagError: If the file is missing or corrupted.
    """
    try:
        with path.open(encoding="utf-8") as handle:
            return [Chunk.model_validate_json(line)
                    for line in handle if line.strip()]
    except (OSError, ValueError) as exc:
        raise RagError(f"Cannot load chunks from {path}: {exc}") from exc


class Retriever:
    """Lexical retriever over the chunks of the index."""

    def __init__(self, bm25: bm25s.BM25, chunks: List[Chunk]) -> None:
        """Wrap a loaded BM25 index and its chunks.

        Args:
            bm25: The BM25 index, where document i is chunks[i].
            chunks: The chunks of the index.
        """
        self.bm25 = bm25
        self.chunks = chunks

    @classmethod
    def load(cls, index_dir: str | Path) -> "Retriever":
        """Load the index written by the index command.

        Args:
            index_dir: The directory given to the index command.

        Returns:
            A ready-to-use retriever.

        Raises:
            RagError: If the index is missing, corrupted or inconsistent.
        """
        root = Path(index_dir)
        bm25_dir = root / BM25_DIR
        chunks_path = root / CHUNKS_FILE
        if not bm25_dir.is_dir() or not chunks_path.is_file():
            raise RagError(f"No index found in {root}, run the index "
                           "command first")
        try:
            bm25 = bm25s.BM25.load(str(bm25_dir))
        except (OSError, ValueError) as exc:
            raise RagError(f"Cannot load the BM25 index: {exc}") from exc
        chunks = load_chunks(chunks_path)
        num_docs = int(bm25.scores["num_docs"])
        if num_docs != len(chunks):
            raise RagError(f"Index is inconsistent ({num_docs} BM25 "
                           f"documents, {len(chunks)} chunks), rebuild it")
        return cls(bm25, chunks)

    def search_many(self, queries: List[str],
                    k: int) -> List[List[MinimalSource]]:
        """Return the top-k sources for each query.

        All queries are scored in one batch. Chunks with a score of zero
        share no token with the query and are left out, so a query made
        only of stopwords or unknown words returns no sources.

        Args:
            queries: The questions.
            k: The maximum number of sources per question.

        Returns:
            One ranked list of sources per query, best first.
        """
        results: List[List[MinimalSource]] = [[] for _ in queries]
        k = min(k, len(self.chunks))
        if not queries or k <= 0:
            return results
        tokens = tokenize(queries)
        docs, scores = self.bm25.retrieve(tokens, k=k, show_progress=False)
        for row, (doc_ids, doc_scores) in enumerate(zip(docs, scores)):
            results[row] = [
                self.chunks[int(doc_id)].to_source()
                for doc_id, score in zip(doc_ids, doc_scores)
                if score > 0
            ]
        return results

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Return the top-k sources for one query.

        Args:
            query: The question.
            k: The maximum number of sources.

        Returns:
            The ranked sources, best first.
        """
        return self.search_many([query], k)[0]
