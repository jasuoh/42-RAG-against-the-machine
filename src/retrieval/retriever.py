"""Searching the BM25 index."""

from pathlib import Path

import bm25s

from src.config import BM25_DIR, CHUNKS_FILE
from src.io_utils import RagError
from src.models import Chunk, MinimalSource
from src.retrieval.tokenizer import tokenize


def load_chunks(path: Path) -> list[Chunk]:
    """Load the chunks saved by the indexer.

    Args:
        path: The chunks.jsonl file.

    Returns:
        The chunks in index order.
    """
    try:
        with path.open(encoding="utf-8") as handle:
            return [Chunk.model_validate_json(line)
                    for line in handle if line.strip()]
    except (OSError, ValueError) as exc:
        raise RagError(f"Cannot load chunks from {path}: {exc}") from exc


class Retriever:
    """BM25 search over the indexed chunks."""

    def __init__(self, bm25: bm25s.BM25, chunks: list[Chunk]) -> None:
        """Store the index and its chunks.

        Args:
            bm25: BM25 index, document i is chunks[i].
            chunks: The chunks.
        """
        self.bm25 = bm25
        self.chunks = chunks

    @classmethod
    def load(cls, index_dir: str | Path) -> "Retriever":
        """Load the index from index_dir.

        Args:
            index_dir: Directory written by the index command.

        Returns:
            The retriever.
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

    def search_many(self, queries: list[str],
                    k: int) -> list[list[MinimalSource]]:
        """Return the top k sources for each query.

        Args:
            queries: The questions.
            k: Max number of sources per question.

        Returns:
            One list of sources per query, best first.
        """
        results: list[list[MinimalSource]] = [[] for _ in queries]
        k = min(k, len(self.chunks))
        if not queries or k <= 0:
            return results
        tokens = tokenize(queries)
        docs, scores = self.bm25.retrieve(tokens, k=k, show_progress=False)
        for row, (doc_ids, doc_scores) in enumerate(zip(docs, scores)):
            # score 0 means no common token with the query
            results[row] = [
                self.chunks[int(doc_id)].to_source()
                for doc_id, score in zip(doc_ids, doc_scores)
                if score > 0
            ]
        return results

    def search(self, query: str, k: int) -> list[MinimalSource]:
        """Return the top k sources for one query.

        Args:
            query: The question.
            k: Max number of sources.

        Returns:
            The sources, best first.
        """
        return self.search_many([query], k)[0]
