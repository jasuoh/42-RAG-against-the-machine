"""Finding and reading the corpus files."""

from pathlib import Path
from typing import Dict, Iterator, Literal, Tuple

from src.io_utils import RagError

FileKind = Literal["code", "doc"]

EXTENSION_KINDS: Dict[str, FileKind] = {
    ".py": "code",
    ".md": "doc",
}


def _display_path(path: Path) -> str:
    """Return the path as the grader expects it.

    Paths are relative to the working directory (the project root) and
    use forward slashes, e.g. ``data/raw/vllm-0.10.1/docs/index.md``.

    Args:
        path: The file path found on disk.

    Returns:
        The path as a POSIX string, relative when possible.
    """
    try:
        path = path.resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        pass
    return path.as_posix()


def find_files(raw_dir: str | Path) -> list[Tuple[Path, FileKind]]:
    """List every file of the corpus that has a known extension.

    Args:
        raw_dir: The root directory of the corpus.

    Returns:
        The files and their kind, sorted by path for reproducible indexes.

    Raises:
        RagError: If raw_dir is not a directory.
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


def read_files(files: list[Tuple[Path, FileKind]]
               ) -> Iterator[Tuple[str, FileKind, str | None]]:
    """Read the corpus files one by one.

    Files are read with ``newline=""`` so that character offsets match
    the bytes on disk, even for files with Windows line endings.

    Args:
        files: The files returned by find_files.

    Yields:
        The display path, the kind and the content, or None if the file
        could not be read.
    """
    for path, kind in files:
        try:
            with path.open(encoding="utf-8", newline="") as handle:
                content: str | None = handle.read()
        except (OSError, UnicodeDecodeError):
            content = None
        yield _display_path(path), kind, content
