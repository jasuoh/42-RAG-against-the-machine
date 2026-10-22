"""Reading and writing the JSON files used by the CLI."""

from pathlib import Path
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

ModelT = TypeVar("ModelT", bound=BaseModel)


class RagError(Exception):
    """An expected error that the CLI reports without a traceback."""


def load_model(path: str | Path, model: Type[ModelT]) -> ModelT:
    """Load and validate a JSON file.

    Args:
        path: The JSON file to read.
        model: The pydantic model the file must conform to.

    Returns:
        The validated model instance.

    Raises:
        RagError: If the file is missing, unreadable or invalid.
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
    """Write a model as indented JSON into a directory.

    Args:
        instance: The model to serialize.
        directory: The target directory, created if needed.
        filename: The name of the file inside the directory.

    Returns:
        The path of the written file.

    Raises:
        RagError: If the file cannot be written.
    """
    target = Path(directory) / filename
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            handle.write(instance.model_dump_json(indent=4))
    except OSError as exc:
        raise RagError(f"Cannot write {target}: {exc}") from exc
    return target
