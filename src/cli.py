"""Command-line interface, exposed through Python Fire."""

import functools
import sys
from typing import Any, Callable, TypeVar, cast

from src.indexer import build_index
from src.io_utils import RagError

FuncT = TypeVar("FuncT", bound=Callable[..., Any])

DEFAULT_RAW_DIR = "data/raw"
DEFAULT_INDEX_DIR = "data/processed"
DEFAULT_MAX_CHUNK_SIZE = 2000
MAX_CHUNK_SIZE_LIMIT = 2000
DEFAULT_K = 10


def _report_errors(func: FuncT) -> FuncT:
    """Turn every exception of a command into a short message and exit 1."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except RagError as exc:
            print(f"Error: {exc}", file=sys.stderr)
        except KeyboardInterrupt:
            print("Interrupted.", file=sys.stderr)
        except Exception as exc:
            print(f"Unexpected error: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
        sys.exit(1)

    return cast(FuncT, wrapper)


def _check_k(k: Any) -> int:
    """Validate the number of results requested.

    Args:
        k: The raw value received from the command line.

    Returns:
        k as a positive integer.

    Raises:
        RagError: If k is not a positive integer.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise RagError(f"--k must be a positive integer, got {k!r}")
    return k


def _check_query(query: Any) -> str:
    """Validate a single query.

    Args:
        query: The raw value received from the command line.

    Returns:
        The stripped query.

    Raises:
        RagError: If the query is empty.
    """
    text = str(query).strip()
    if not text:
        raise RagError("The query must not be empty")
    return text


class RagCLI:
    """Retrieval-augmented question answering over the vLLM codebase."""

    @_report_errors
    def index(self, max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
              raw_dir: str = DEFAULT_RAW_DIR,
              index_dir: str = DEFAULT_INDEX_DIR) -> None:
        """Chunk every file of raw_dir and save the index to index_dir."""
        if (isinstance(max_chunk_size, bool)
                or not isinstance(max_chunk_size, int)
                or not 0 < max_chunk_size <= MAX_CHUNK_SIZE_LIMIT):
            raise RagError(
                "--max_chunk_size must be an integer between 1 and "
                f"{MAX_CHUNK_SIZE_LIMIT}, got {max_chunk_size!r}"
            )
        meta = build_index(raw_dir, index_dir, max_chunk_size)
        print(f"Indexed {meta.num_chunks} chunks from {meta.num_files} "
              "files.")
        if meta.skipped_files:
            print(f"Skipped {len(meta.skipped_files)} unreadable file(s).")
        print(f"Ingestion complete! Indices saved under {index_dir}/")

    @_report_errors
    def search(self, query: str, k: int = DEFAULT_K,
               index_dir: str = DEFAULT_INDEX_DIR) -> None:
        """Print the top-k sources for a single query."""
        _check_query(query)
        _check_k(k)
        raise RagError("search is not implemented yet")

    @_report_errors
    def search_dataset(self, dataset_path: str, save_directory: str,
                       k: int = DEFAULT_K,
                       index_dir: str = DEFAULT_INDEX_DIR) -> None:
        """Search every question of a dataset and save the results."""
        _check_k(k)
        raise RagError("search_dataset is not implemented yet")

    @_report_errors
    def answer(self, query: str, k: int = DEFAULT_K,
               index_dir: str = DEFAULT_INDEX_DIR) -> None:
        """Answer a single query from the retrieved context."""
        _check_query(query)
        _check_k(k)
        raise RagError("answer is not implemented yet")

    @_report_errors
    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str,
                       index_dir: str = DEFAULT_INDEX_DIR) -> None:
        """Generate answers for saved search results."""
        raise RagError("answer_dataset is not implemented yet")

    @_report_errors
    def evaluate(self, student_search_results_path: str,
                 dataset_path: str) -> None:
        """Print recall@k of saved search results against ground truth."""
        raise RagError("evaluate is not implemented yet")
