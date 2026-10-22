"""Finding and reading the corpus files."""

from pathlib import Path
from typing import Iterator, Literal

from src.io_utils import RagError

FileKind = Literal["code", "doc"]

EXTENSION_KINDS: dict[str, FileKind] = {
    ".py": "code",
    ".md": "doc",
}


def _display_path(path: Path) -> str:
    """Return the path relative to the cwd, with forward slashes."""
    try:
        path = path.resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        pass
    return path.as_posix()


def find_files(raw_dir: str | Path) -> list[tuple[Path, FileKind]]:
    """List all .py and .md files of the corpus.

    Args:
        raw_dir: Root directory of the corpus.

    Returns:
        The files with their kind, sorted by path.
    """
    root = Path(raw_dir)
    if not root.is_dir():
        raise RagError(f"Corpus directory not found: {root}")
    files = []
    for path in sorted(root.rglob("*")):
        kind = EXTENSION_KINDS.get(path.suffix.lower())
        if kind is not None and path.is_file():
            files.append((path, kind))
    return files


def read_files(files: list[tuple[Path, FileKind]]
               ) -> Iterator[tuple[str, FileKind, str | None]]:
    """Read the files one by one.

    Args:
        files: Files from find_files.

    Yields:
        Path, kind and content (None if unreadable).
    """
    for path, kind in files:
        # newline="" keeps \r\n, so offsets match the file on disk
        content = None
        try:
            with path.open(encoding="utf-8", newline="") as handle:
                content = handle.read()
        except (OSError, UnicodeDecodeError):
            pass
        yield _display_path(path), kind, content
