# All downloads stay inside the repo: uv packages in .cache/uv (set in
# pyproject.toml), Hugging Face models in .cache/huggingface.
export HF_HOME	:= $(CURDIR)/.cache/huggingface

PYTHON	:= uv run python
ARGS	?=

install:
	uv sync

# Usage: make run ARGS="search 'How to enable LoRA?' --k 5"
run:
	$(PYTHON) -m src $(ARGS)

debug:
	$(PYTHON) -m pdb -m src $(ARGS)

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .mypy_cache

fclean: clean
	rm -rf .venv .cache data/processed data/output

lint:
	uv run flake8 .
	uv run mypy .

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

.PHONY: install run debug clean fclean lint lint-strict
