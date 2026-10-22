"""Entry point: uv run python -m src <command>."""

import fire

from src.cli import RagCLI


def main() -> None:
    """Start the CLI."""
    fire.Fire(RagCLI)


if __name__ == "__main__":
    main()
