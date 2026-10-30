"""Searching the BM25 and embedding indexes."""

import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

import bm25s
import numpy as np

from src.config import (BM25_DIR, CHUNKS_FILE, EMBEDDINGS_FILE, META_FILE,
                        QUERY_CACHE_FILE, RRF_C, RRF_POOL)
from src.io_utils import RagError, load_model
from src.models import Chunk, IndexMeta, MinimalSource
from src.retrieval.embedder import embed, load_embedder
from src.retrieval.tokenizer import tokenize

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

Method = Literal["bm25", "semantic", "hybrid"]
METHODS: tuple[str, ...] = get_args(Method)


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


def load_embeddings(path: Path, num_chunks: int) -> np.ndarray:
    """Load the embedding matrix saved by the indexer.

    Args:
        path: The embeddings.npy file.
        num_chunks: Expected number of rows.

    Returns:
        The matrix, row i is the vector of chunk i.
    """
    try:
        vectors = np.load(path)
    except (OSError, ValueError) as exc:
        raise RagError(f"Cannot load embeddings from {path}: {exc}") from exc
    if vectors.ndim != 2 or vectors.shape[0] != num_chunks:
        raise RagError(f"Index is inconsistent ({vectors.shape} embeddings, "
                       f"{num_chunks} chunks), rebuild it")
    return np.asarray(vectors, dtype=np.float32)


def load_query_cache(path: Path, num_chunks: int) -> dict[str, list[int]]:
    """Load the saved query results, empty if missing or unreadable.

    Args:
        path: The query_cache.json file.
        num_chunks: Number of chunks, larger ids are dropped.

    Returns:
        Chunk ids best first, by cache key.
    """
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        # the cache only speeds things up, start empty
        return {}
    if not isinstance(data, dict):
        return {}
    # an entry with a bad id is dropped, it is just searched again
    return {key: ids for key, ids in data.items()
            if isinstance(ids, list)
            and all(isinstance(i, int) and 0 <= i < num_chunks
                    for i in ids)}


def rrf(rankings: list[list[int]], k: int, c: int = RRF_C) -> list[int]:
    """Fuse ranked id lists with Reciprocal Rank Fusion.

    Every list votes 1 / (c + rank) for each id it contains, rank
    starting at 1. Only ranks count, so the scores of the lists don't
    need to be comparable.

    Args:
        rankings: Id lists, each best first.
        k: Max number of ids returned.
        c: Damping constant, larger values flatten the top ranks.

    Returns:
        The k ids with the most votes, best first.
    """
    scores: dict[int, float] = {}
    for ids in rankings:
        for rank, chunk_id in enumerate(ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (c + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)[:k]


class Retriever:
    """BM25, semantic or hybrid search over the indexed chunks."""

    def __init__(self, bm25: bm25s.BM25, chunks: list[Chunk],
                 embeddings: np.ndarray | None = None,
                 embed_model: str | None = None,
                 cache_path: Path | None = None) -> None:
        """Store the indexes and their chunks.

        Args:
            bm25: BM25 index, document i is chunks[i].
            chunks: The chunks.
            embeddings: Embedding matrix, row i is chunks[i], if built.
            embed_model: Model that built the embeddings.
            cache_path: File to keep query results in, None for memory only.
        """
        self.bm25 = bm25
        self.chunks = chunks
        self.embeddings = embeddings
        self.embed_model = embed_model
        # loaded on the first semantic search only
        self._embedder: "SentenceTransformer | None" = None
        self.cache_path = cache_path
        # "method:k:query" -> chunk ids best first
        self.query_cache: dict[str, list[int]] = (
            load_query_cache(cache_path, len(chunks)) if cache_path else {})
        # the API searches from several threads, the cache is shared
        self._lock = threading.Lock()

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

        meta = load_model(root / META_FILE, IndexMeta)
        cache_path = root / QUERY_CACHE_FILE
        embeddings_path = root / EMBEDDINGS_FILE
        if meta.embed_model is None or not embeddings_path.is_file():
            return cls(bm25, chunks, cache_path=cache_path)
        embeddings = load_embeddings(embeddings_path, len(chunks))
        return cls(bm25, chunks, embeddings, meta.embed_model, cache_path)

    def search_many(self, queries: list[str], k: int,
                    method: Method = "bm25") -> list[list[MinimalSource]]:
        """Return the top k sources for each query.

        Args:
            queries: The questions.
            k: Max number of sources per question.
            method: "bm25" (lexical), "semantic" (embeddings) or
                "hybrid" (both, fused with RRF).

        Returns:
            One list of sources per query, best first.
        """
        k = min(k, len(self.chunks))
        if not queries or k <= 0:
            return [[] for _ in queries]
        keys = [f"{method}:{k}:{query}" for query in queries]
        with self._lock:
            # dict keeps order and drops repeated questions
            missing = list(dict.fromkeys(
                query for query, key in zip(queries, keys)
                if key not in self.query_cache))
            if missing:
                if method == "semantic":
                    ranked = self._semantic_ids(missing, k)
                elif method == "hybrid":
                    ranked = self._hybrid_ids(missing, k)
                else:
                    ranked = self._bm25_ids(missing, k)
                for query, ids in zip(missing, ranked):
                    self.query_cache[f"{method}:{k}:{query}"] = ids
                self._save_cache()
            found = [self.query_cache[key] for key in keys]
        return [[self.chunks[i].to_source() for i in ids] for ids in found]

    def search(self, query: str, k: int,
               method: Method = "bm25") -> list[MinimalSource]:
        """Return the top k sources for one query.

        Args:
            query: The question.
            k: Max number of sources.
            method: "bm25" (lexical), "semantic" (embeddings) or
                "hybrid" (both, fused with RRF).

        Returns:
            The sources, best first.
        """
        return self.search_many([query], k, method)[0]

    def _save_cache(self) -> None:
        """Write the query cache to its file, if it has one."""
        if self.cache_path is None:
            return
        try:
            with self.cache_path.open("w", encoding="utf-8") as handle:
                json.dump(self.query_cache, handle)
        except OSError as exc:
            # a read-only index still works, just without a saved cache
            print(f"Warning: cannot save the query cache: {exc}")

    def _bm25_ids(self, queries: list[str], k: int) -> list[list[int]]:
        """Return the ids of the top k chunks by BM25, best first."""
        docs, scores = self.bm25.retrieve(tokenize(queries), k=k,
                                          show_progress=False)
        # score 0 means no common token with the query
        return [[int(doc_id) for doc_id, score in zip(doc_ids, doc_scores)
                 if score > 0]
                for doc_ids, doc_scores in zip(docs, scores)]

    def _semantic_ids(self, queries: list[str], k: int) -> list[list[int]]:
        """Return the ids of the top k chunks by cosine, best first."""
        if self.embeddings is None or self.embed_model is None:
            raise RagError("The index has no embeddings, rebuild it with "
                           "the index command (without --noembed)")
        if self._embedder is None:
            self._embedder = load_embedder(self.embed_model)
        # (queries x dim) @ (dim x chunks): cosine of every pair
        scores = embed(self._embedder, queries) @ self.embeddings.T
        # the k best in any order, then sort only those k
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        ranked = []
        for row, ids in zip(scores, top):
            # scores of the k candidates, then their order best first
            candidate_scores = row[ids]
            order = np.argsort(-candidate_scores)
            best_first = ids[order]
            ranked.append([int(i) for i in best_first])
        return ranked

    def _hybrid_ids(self, queries: list[str], k: int) -> list[list[int]]:
        """Return the ids of the top k chunks by RRF of both, best first."""
        # more candidates than k, so the two lists can overlap
        pool = min(len(self.chunks), max(k * 3, RRF_POOL))
        lexical = self._bm25_ids(queries, pool)
        semantic = self._semantic_ids(queries, pool)
        return [rrf([lex, sem], k) for lex, sem in zip(lexical, semantic)]
