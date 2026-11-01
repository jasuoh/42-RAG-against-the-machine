# All downloads stay inside the repo: uv packages in .cache/uv (set in
# pyproject.toml), Hugging Face models in .cache/huggingface.
export HF_HOME	:= $(CURDIR)/.cache/huggingface

PYTHON	:= uv run python
ARGS	?=

# Defaults of the shortcut rules, override on the command line:
#   make search QUERY="How to enable LoRA?" K=5 METHOD=hybrid
#   make search_dataset DATASET=code
QUERY		?= How do I load a LoRA adapter at runtime?
K			?= 10
METHOD		?= bm25
DATASET		?= docs
# BM25 only by default (mandatory part), "make index_embed" for the bonus
INDEX_ARGS	?= --noembed

DATASETS_DIR	:= data/datasets_public/public
UNANSWERED		= $(DATASETS_DIR)/UnansweredQuestions/dataset_$(DATASET)_public.json
ANSWERED		= $(DATASETS_DIR)/AnsweredQuestions/dataset_$(DATASET)_public.json
SEARCH_DIR		:= data/output/search_results
ANSWER_DIR		:= data/output/search_results_and_answer
SEARCH_RESULTS	= $(SEARCH_DIR)/dataset_$(DATASET)_public.json

install:
	uv sync

# Usage: make run ARGS="search 'How to enable LoRA?' --k 5"
run:
	$(PYTHON) -m src $(ARGS)

debug:
	$(PYTHON) -m pdb -m src $(ARGS)

index:
	$(PYTHON) -m src index $(INDEX_ARGS) $(ARGS)

# BM25 and embeddings, needed for --method semantic / hybrid
index_embed:
	$(PYTHON) -m src index $(ARGS)

search:
	$(PYTHON) -m src search "$(QUERY)" --k $(K) --method $(METHOD) $(ARGS)

search_dataset:
	$(PYTHON) -m src search_dataset --dataset_path $(UNANSWERED) \
		--save_directory $(SEARCH_DIR) --k $(K) --method $(METHOD) $(ARGS)

evaluate:
	$(PYTHON) -m src evaluate --student_search_results_path $(SEARCH_RESULTS) \
		--dataset_path $(ANSWERED) $(ARGS)

answer:
	$(PYTHON) -m src answer "$(QUERY)" --k $(K) --method $(METHOD) $(ARGS)

answer_dataset:
	$(PYTHON) -m src answer_dataset \
		--student_search_results_path $(SEARCH_RESULTS) \
		--save_directory $(ANSWER_DIR) $(ARGS)

serve:
	$(PYTHON) -m src serve $(ARGS)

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

.PHONY: install run debug index index_embed search search_dataset evaluate \
	answer answer_dataset serve clean fclean lint lint-strict
