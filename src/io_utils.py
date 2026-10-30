"""Shared helpers: user errors, JSON files and the model cache."""

import os
from pathlib import Path

from pydantic import BaseModel, ValidationError


class RagError(Exception):
    """Error shown to the user without a traceback."""


def use_local_hf_cache() -> None:
    """Keep Hugging Face downloads in .cache/huggingface of the repo.

    Must run before huggingface_hub is imported, it reads HF_HOME once.
    """
    os.environ.setdefault("HF_HOME",
                          str(Path.cwd() / ".cache" / "huggingface"))


def load_model[M: BaseModel](path: str | Path, model: type[M]) -> M:
    """Load a JSON file and validate it.

    Args:
        path: JSON file to read.
        model: Pydantic model of the file.

    Returns:
        The parsed model.
    """
    file = Path(path)
    if not file.is_file():
        raise RagError(f"File not found: {file}")
    try:
        with file.open(encoding="utf-8") as handle:
            content = handle.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise RagError(f"Cannot read {file}: {exc}") from exc
    try:
        return model.model_validate_json(content)
    except ValidationError as exc:
        raise RagError(
            f"{file} is not a valid {model.__name__}: "
            f"{exc.error_count()} error(s), first: {exc.errors()[0]['msg']}"
        ) from exc


def save_model(instance: BaseModel, directory: str | Path,
               filename: str) -> Path:
    """Save a model as JSON.

    Args:
        instance: Model to save.
        directory: Output directory, created if missing.
        filename: Name of the file.

    Returns:
        Path of the written file.
    """
    target = Path(directory) / filename
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            handle.write(instance.model_dump_json(indent=4))
    except OSError as exc:
        raise RagError(f"Cannot write {target}: {exc}") from exc
    return target
