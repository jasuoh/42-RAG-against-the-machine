"""Command-line interface, exposed through Python Fire."""

import functools
import sys
from pathlib import Path
from typing import Any, Callable, TypeVar, cast

from tqdm import tqdm

from src.config import (DEFAULT_INDEX_DIR, DEFAULT_K, DEFAULT_MAX_CHUNK_SIZE,
                        DEFAULT_RAW_DIR, MAX_CHUNK_SIZE_LIMIT)
from src.generation.generator import DEFAULT_MODEL, Generator
from src.indexer import build_index
from src.io_utils import RagError, load_model, save_model
from src.models import (MinimalAnswer, MinimalSearchResults, RagDataset,
                        StudentSearchResults, StudentSearchResultsAndAnswer)
from src.retrieval.retriever import Retriever

FuncT = TypeVar("FuncT", bound=Callable[..., Any])

SEARCH_BATCH_SIZE = 50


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


def _check_path(value: Any, option: str) -> str:
    """Validate a path option.

    Args:
        value: The raw value received from the command line.
        option: The option name, for the error message.

    Returns:
        The path as a string.

    Raises:
        RagError: If the value is empty or not a string.
    """
    if not isinstance(value, str) or not value.strip():
        raise RagError(f"--{option} must be a path, got {value!r}")
    return value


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
        raw_dir = _check_path(raw_dir, "raw_dir")
        index_dir = _check_path(index_dir, "index_dir")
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
        question = _check_query(query)
        k = _check_k(k)
        retriever = Retriever.load(_check_path(index_dir, "index_dir"))
        result = MinimalSearchResults(
            question_id="query",
            question=question,
            retrieved_sources=retriever.search(question, k),
        )
        if not result.retrieved_sources:
            print("No relevant source found.", file=sys.stderr)
        print(result.model_dump_json(indent=4))

    @_report_errors
    def search_dataset(self, dataset_path: str, save_directory: str,
                       k: int = DEFAULT_K,
                       index_dir: str = DEFAULT_INDEX_DIR) -> None:
        """Search every question of a dataset and save the results."""
        dataset_path = _check_path(dataset_path, "dataset_path")
        save_directory = _check_path(save_directory, "save_directory")
        k = _check_k(k)
        dataset = load_model(dataset_path, RagDataset)
        questions = dataset.rag_questions
        print(f"Loaded {len(questions)} questions from {dataset_path}")
        retriever = Retriever.load(_check_path(index_dir, "index_dir"))

        results: list[MinimalSearchResults] = []
        with tqdm(total=len(questions), desc="Searching",
                  unit="question") as progress:
            for start in range(0, len(questions), SEARCH_BATCH_SIZE):
                batch = questions[start:start + SEARCH_BATCH_SIZE]
                sources = retriever.search_many(
                    [q.question for q in batch], k)
                results.extend(
                    MinimalSearchResults(
                        question_id=q.question_id,
                        question=q.question,
                        retrieved_sources=found,
                    )
                    for q, found in zip(batch, sources)
                )
                progress.update(len(batch))

        output = StudentSearchResults(search_results=results, k=k)
        path = save_model(output, save_directory, Path(dataset_path).name)
        print(f"Saved student_search_results to {path}")

    @_report_errors
    def answer(self, query: str, k: int = DEFAULT_K,
               index_dir: str = DEFAULT_INDEX_DIR,
               model_name: str = DEFAULT_MODEL) -> None:
        """Answer a single query from the retrieved context."""
        question = _check_query(query)
        k = _check_k(k)
        retriever = Retriever.load(_check_path(index_dir, "index_dir"))
        sources = retriever.search(question, k)
        generator = Generator(_check_path(model_name, "model_name"))
        result = MinimalAnswer(
            question_id="query",
            question=question,
            retrieved_sources=sources,
            answer=generator.answer(question, sources),
        )
        print(result.model_dump_json(indent=4))

    @_report_errors
    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str,
                       model_name: str = DEFAULT_MODEL) -> None:
        """Generate answers for saved search results."""
        results_path = _check_path(student_search_results_path,
                                   "student_search_results_path")
        save_directory = _check_path(save_directory, "save_directory")
        search = load_model(results_path, StudentSearchResults)
        print(f"Loaded {len(search.search_results)} questions from "
              f"{results_path}")
        generator = Generator(_check_path(model_name, "model_name"))

        answers: list[MinimalAnswer] = []
        for result in tqdm(search.search_results, desc="Answering",
                           unit="question"):
            answers.append(MinimalAnswer(
                **result.model_dump(),
                answer=generator.answer(result.question,
                                        result.retrieved_sources),
            ))
        print(f"Processed {len(answers)} of {len(search.search_results)} "
              "questions")

        output = StudentSearchResultsAndAnswer(search_results=answers,
                                               k=search.k)
        path = save_model(output, save_directory, Path(results_path).name)
        print(f"Saved student_search_results_and_answer to {path}")

    @_report_errors
    def evaluate(self, student_search_results_path: str,
                 dataset_path: str) -> None:
        """Print recall@k of saved search results against ground truth."""
        raise RagError("evaluate is not implemented yet")
