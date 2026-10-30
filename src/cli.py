"""CLI of the project, built with Fire."""

import functools
import sys
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm

from src.config import (DEFAULT_INDEX_DIR, DEFAULT_K, DEFAULT_MAX_CHUNK_SIZE,
                        DEFAULT_PORT, DEFAULT_RAW_DIR, MAX_CHUNK_SIZE_LIMIT)
from src.evaluation import RECALL_KS, recall_at_k
from src.generation.generator import DEFAULT_MODEL, Generator
from src.indexer import build_index
from src.io_utils import RagError, load_model, save_model
from src.models import (MinimalAnswer, MinimalSearchResults, RagDataset,
                        StudentSearchResults, StudentSearchResultsAndAnswer)
from src.retrieval.retriever import METHODS, Method, Retriever

SEARCH_BATCH_SIZE = 50


def _report_errors(func: Callable[..., Any]) -> Callable[..., Any]:
    """Print errors of a command as a short message and exit with 1."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        """Run the command, report its errors."""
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

    return wrapper


def _check_k(k: Any) -> int:
    """Check that k is a positive integer and return it."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise RagError(f"--k must be a positive integer, got {k!r}")
    return k


def _check_query(query: Any) -> str:
    """Check that the query is not empty and return it stripped."""
    text = str(query).strip()
    if not text:
        raise RagError("The query must not be empty")
    return text


def _check_method(method: Any) -> Method:
    """Check that the search method is known and return it."""
    if method not in METHODS:
        raise RagError(f"--method must be one of {', '.join(METHODS)}, "
                       f"got {method!r}")
    result: Method = method
    return result


def _check_path(value: Any, option: str) -> str:
    """Check that a path option is a non empty string.

    Args:
        value: Value from the command line.
        option: Name of the option, for the error message.

    Returns:
        The path.
    """
    if not isinstance(value, str) or not value.strip():
        raise RagError(f"--{option} must be a path, got {value!r}")
    return value


class RagCLI:
    """RAG over the vLLM codebase."""

    @_report_errors
    def index(self, max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
              raw_dir: str = DEFAULT_RAW_DIR,
              index_dir: str = DEFAULT_INDEX_DIR,
              embed: bool = True, full: bool = False) -> None:
        """Chunk every file of raw_dir and save the index to index_dir.

        Only new or changed files are chunked and embedded again. Use
        --full to rebuild everything (e.g. after changing the chunker)
        and --noembed to skip the semantic index (faster).
        """
        if (isinstance(max_chunk_size, bool)
                or not isinstance(max_chunk_size, int)
                or not 0 < max_chunk_size <= MAX_CHUNK_SIZE_LIMIT):
            raise RagError(
                "--max_chunk_size must be an integer between 1 and "
                f"{MAX_CHUNK_SIZE_LIMIT}, got {max_chunk_size!r}"
            )
        raw_dir = _check_path(raw_dir, "raw_dir")
        index_dir = _check_path(index_dir, "index_dir")
        meta, changes = build_index(raw_dir, index_dir, max_chunk_size,
                                    bool(embed), bool(full))
        if changes.up_to_date:
            print(f"Index is up to date ({meta.num_chunks} chunks from "
                  f"{meta.num_files} files), nothing to do.")
            return
        print(f"Indexed {meta.num_chunks} chunks from {meta.num_files} "
              f"files: {len(changes.changed)} new or changed, "
              f"{changes.reused} unchanged, {len(changes.removed)} removed.")
        for path in changes.changed[:10]:
            print(f"  re-indexed {path}")
        if len(changes.changed) > 10:
            print(f"  ... and {len(changes.changed) - 10} more")
        if meta.embed_model is not None:
            print(f"Embedded {changes.embedded} of {meta.num_chunks} "
                  "chunks, the others were reused.")
        if meta.embed_model is None:
            print("No semantic index (embeddings) was built.")
        if meta.skipped_files:
            print(f"Skipped {len(meta.skipped_files)} unreadable file(s).")
        print(f"Ingestion complete! Indices saved under {index_dir}/")

    @_report_errors
    def search(self, query: str, k: int = DEFAULT_K,
               index_dir: str = DEFAULT_INDEX_DIR,
               method: str = "bm25") -> None:
        """Print the top-k sources for a single query."""
        question = _check_query(query)
        k = _check_k(k)
        search_method = _check_method(method)
        retriever = Retriever.load(_check_path(index_dir, "index_dir"))
        result = MinimalSearchResults(
            question_id="query",
            question=question,
            retrieved_sources=retriever.search(question, k, search_method),
        )
        if not result.retrieved_sources:
            print("No relevant source found.", file=sys.stderr)
        print(result.model_dump_json(indent=4))

    @_report_errors
    def search_dataset(self, dataset_path: str, save_directory: str,
                       k: int = DEFAULT_K,
                       index_dir: str = DEFAULT_INDEX_DIR,
                       method: str = "bm25") -> None:
        """Search every question of a dataset and save the results."""
        dataset_path = _check_path(dataset_path, "dataset_path")
        save_directory = _check_path(save_directory, "save_directory")
        k = _check_k(k)
        search_method = _check_method(method)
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
                    [q.question for q in batch], k, search_method)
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
               model_name: str = DEFAULT_MODEL,
               method: str = "bm25") -> None:
        """Answer a single query from the retrieved context."""
        question = _check_query(query)
        k = _check_k(k)
        search_method = _check_method(method)
        retriever = Retriever.load(_check_path(index_dir, "index_dir"))
        sources = retriever.search(question, k, search_method)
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

        answers = []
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
        results_path = _check_path(student_search_results_path,
                                   "student_search_results_path")
        dataset_path = _check_path(dataset_path, "dataset_path")
        search = load_model(results_path, StudentSearchResults)
        dataset = load_model(dataset_path, RagDataset)
        ks = [k for k in RECALL_KS if k <= search.k] or [search.k]
        recalls, count, missing = recall_at_k(search.search_results,
                                              dataset, ks)
        if count == 0:
            raise RagError(f"{dataset_path} has no question with sources")
        print(f"Evaluated {count} questions (k={search.k})")
        if missing:
            print(f"Warning: {missing} question(s) have no search result "
                  "and count as 0", file=sys.stderr)
        print(" ".join(f"Recall@{k}: {recalls[k]:.3f}" for k in ks))

    @_report_errors
    def serve(self, port: int = DEFAULT_PORT,
              index_dir: str = DEFAULT_INDEX_DIR,
              model_name: str = DEFAULT_MODEL) -> None:
        """Start the local HTTP API on 127.0.0.1."""
        if (isinstance(port, bool) or not isinstance(port, int)
                or not 0 < port < 65536):
            raise RagError("--port must be an integer between 1 and 65535, "
                           f"got {port!r}")
        # imported here, only this command needs them
        import uvicorn

        from src.api import create_app

        # loaded before the server starts, so a missing index fails here
        retriever = Retriever.load(_check_path(index_dir, "index_dir"))
        app = create_app(retriever, _check_path(model_name, "model_name"))
        print(f"API on http://127.0.0.1:{port} (docs: /docs)")
        uvicorn.run(app, host="127.0.0.1", port=port)
