*This project has been created as part of the 42 curriculum by jawosylu.*

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about the
[vLLM](https://github.com/vllm-project/vllm) codebase (v0.10.1).

The repository is split into chunks and indexed with **BM25**. For a question,
the system returns the most relevant **source locations** (file path and
character span), then passes their text to **Qwen/Qwen3-0.6B**, which writes an
answer grounded in those snippets. Retrieval quality is measured with
**recall@k** against a ground-truth dataset.

Everything runs locally on a CPU: no API, no GPU.

## Instructions

### Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- ~2 GB of free disk space (CPU PyTorch and the Qwen model weights)

### Installation

```sh
make install          # uv sync
```

All downloads stay inside the repository: Python packages in `.cache/uv`,
the model in `.cache/huggingface` (downloaded on the first `answer` call).

### Usage

Every command is run as `uv run python -m src <command> [options]`, or through
the Makefile with `make run ARGS="<command> [options]"`.

| Command | Description |
|---|---|
| `index [--max_chunk_size 2000]` | Chunk `data/raw/` and save the index to `data/processed/` |
| `search <query> [--k 10]` | Print the top-k sources for one question |
| `search_dataset --dataset_path <file> --save_directory <dir> [--k 10]` | Search every question of a dataset, write `StudentSearchResults` |
| `answer <query> [--k 10]` | Retrieve sources and generate an answer for one question |
| `answer_dataset --student_search_results_path <file> --save_directory <dir>` | Generate answers for saved search results, write `StudentSearchResultsAndAnswer` |
| `evaluate --student_search_results_path <file> --dataset_path <file>` | Print recall@1/3/5/10 against a ground-truth dataset |
| `serve [--port 8000]` | Start the local HTTP API (bonus), see [Local HTTP API](#local-http-api) |

Optional options: `--index_dir` (all search and answer commands), `--raw_dir`
(`index`), `--model_name` (answer commands and `serve`, default
`Qwen/Qwen3-0.6B`, see [Other LLM models](#other-llm-models)).

### Makefile

| Rule | Action |
|---|---|
| `install` | Install the dependencies with uv |
| `run` | Run the CLI with `ARGS` |
| `debug` | Run the CLI under `pdb` |
| `clean` | Remove `__pycache__` and `.mypy_cache` |
| `fclean` | `clean` + remove `.venv`, `.cache`, the index and the outputs |
| `lint` | `flake8` + `mypy` with the required flags (set in `pyproject.toml`) |
| `lint-strict` | `flake8` + `mypy --strict` |

## Example usage

```sh
# 1. Build the index
uv run python -m src index --max_chunk_size 2000

# 2. Search one question
uv run python -m src search "How do I load a LoRA adapter at runtime?" --k 5

# 3. Search a whole dataset
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results/UnansweredQuestions \
    --k 10

# 4. Measure recall@k
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

# 5. Generate answers
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Example output of `answer "What HTTP endpoint is used to dynamically load a
LoRA adapter in vLLM?" --k 2`:

```json
{
    "question_id": "query",
    "question": "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?",
    "retrieved_sources": [
        {
            "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
            "first_character_index": 4695,
            "last_character_index": 6098
        },
        {
            "file_path": "data/raw/vllm-0.10.1/vllm/plugins/lora_resolvers/README.md",
            "first_character_index": 0,
            "last_character_index": 829
        }
    ],
    "answer": "The HTTP endpoint used to dynamically load a LoRA adapter in vLLM is `/v1/load_lora_adapter`."
}
```

## Local HTTP API

The `serve` command exposes search and answering over HTTP, so the system can
be used by any program, not only through the CLI.

```sh
uv run python -m src serve --port 8000     # or: make run ARGS="serve"
```

The server only listens on `127.0.0.1`. The index is loaded once at startup
(a missing index fails before the server starts), the model on the first
`/answer` call, and both stay in memory for every following request.

| Endpoint | Body | Response |
|---|---|---|
| `POST /search` | `{"query": str, "k": int = 10}` | `MinimalSearchResults` |
| `POST /answer` | `{"query": str, "k": int = 10}` | `MinimalAnswer` |

```sh
curl -X POST localhost:8000/search -H "Content-Type: application/json" \
     -d '{"query": "How do I load a LoRA adapter at runtime?", "k": 3}'
```

Interactive documentation, where every endpoint can be tried from the
browser, is generated at `http://127.0.0.1:8000/docs`.

- **Validation:** an empty query, a non-integer or non-positive `k`, or broken
  JSON is rejected with `422`, before any search runs.
- **Errors:** a model that cannot be loaded returns `503` with the error
  message; `/search` keeps working.
- **Concurrency:** answers are generated one at a time, since parallel
  generation on a CPU is not faster.

## System architecture

```
                 ┌───────────── index ─────────────┐
data/raw ──▶ loader ──▶ chunkers ──▶ tokenizer ──▶ BM25 ──▶ data/processed/
                                                             ├─ bm25/
                                                             ├─ chunks.jsonl
                                                             └─ meta.json

                 ┌──────────── search ─────────────┐
question ──▶ tokenizer ──▶ BM25 top-k ──▶ chunk ids ──▶ MinimalSource list

                 ┌──────────── answer ─────────────┐
sources ──▶ re-read spans ──▶ token budget ──▶ prompt ──▶ Qwen3-0.6B ──▶ answer
```

| Module | Role |
|---|---|
| `src/ingest/loader.py` | Finds `.py` and `.md` files, reads them with exact offsets |
| `src/ingest/python_chunker.py`, `markdown_chunker.py` | One chunking strategy per file type |
| `src/ingest/splitting.py` | Shared splitter setup and span verification |
| `src/indexer.py` | Chunks the corpus, builds and saves the BM25 index |
| `src/retrieval/tokenizer.py` | The single tokenizer used for indexing and search |
| `src/retrieval/retriever.py` | Loads the index and runs batched BM25 search |
| `src/generation/context.py` | Re-reads source spans and fits them into the token budget |
| `src/generation/prompt.py` | System prompt and context formatting |
| `src/generation/generator.py` | Loads Qwen and generates the answer |
| `src/evaluation.py` | IoU matching and recall@k |
| `src/models.py` | Pydantic models exchanged between the stages |
| `src/cli.py` | Python Fire CLI, input validation and error handling |
| `src/api.py` | Local HTTP API (FastAPI) over the retriever and the generator |

The stages only exchange pydantic models and JSON files, so each one can be
run, debugged and replaced on its own.

## Chunking strategy

Every chunk is a span `[start, end)` of a corpus file, at most
`--max_chunk_size` characters (default and maximum: 2000).

Both file types use LangChain's `RecursiveCharacterTextSplitter`, with
language-specific separators tried from coarse to fine:

| File type | Separators, in order |
|---|---|
| Python | `class`, `def`, blank line, line, word |
| Markdown | headings `#`–`######`, code fences, horizontal rules, blank line, line, word |

A chunk is only cut at a finer separator if it is still too large, so classes,
functions and documentation sections stay together when they fit.

- **Overlap:** neighbouring chunks share 10 % of their size, so information
  sitting on a chunk boundary is complete in at least one chunk.
- **Exact offsets:** files are read with `newline=""`, so `\r\n` is not
  converted and character indices match the file on disk.
- **Span verification:** LangChain finds the start index with `str.find`,
  which can point to the wrong occurrence of repeated text. Each chunk is kept
  only if `content[start:end]` is exactly its text, so a wrong span can never
  reach the grader.

## Retrieval method

Retrieval uses **BM25** ([bm25s](https://github.com/xhluca/bm25s)), a lexical
ranking function. A chunk scores points for every query token it contains:

- **IDF:** rare tokens (`lora`) count more than common ones (`model`),
- **TF saturation (`k1`):** repeating a token helps, but less and less,
- **length normalisation (`b`):** long chunks do not win just by being long.

Details:

- **Tokenization:** lowercase words of two or more characters, English
  stopwords removed. The same function tokenizes the corpus and the queries,
  since BM25 only matches identical tokens.
- **File path in the index:** each chunk is indexed as
  `file_path + "\n" + text`. The path often names the topic
  (`vllm/lora/models.py`, `docs/features/lora.md`), which helps when the
  chunk text itself does not repeat it. The returned span still covers only
  the file content.
- **Batch search:** `search_dataset` scores 50 questions per call.
- **Zero scores are dropped:** a chunk with score 0 shares no token with the
  question. A nonsense query returns no sources instead of random ones, and
  the LLM is not called.

## Answer generation

- The search results only contain paths and offsets. The text of each span is
  read again from the corpus (with a per-file cache).
- Sources are added best first while they fit in **3000 tokens** and at most
  **5 sources**. The budget is counted with Qwen's tokenizer, because the
  model limit is in tokens, not characters.
- The prompt numbers each snippet with its file path. The system prompt asks
  the model to use only the context, to say so if the answer is missing, and
  to name the source file.
- Generation is greedy (`do_sample=False`, reproducible), limited to 256 new
  tokens, with `repetition_penalty=1.1`. Qwen3's thinking mode is disabled and
  any `<think>` block is removed.
- Without usable sources the model is not called and a fixed answer is
  returned, which prevents hallucinated answers.

### Other LLM models

Any Hugging Face chat model that `transformers` can load with
`AutoModelForCausalLM` can replace Qwen, through `--model_name`:

```sh
uv run python -m src answer "How do I load a LoRA adapter at runtime?" \
    --model_name LiquidAI/LFM2-1.2B

uv run python -m src serve --model_name LiquidAI/LFM2-1.2B
```

| Model | Parameters | Notes |
|---|---|---|
| `Qwen/Qwen3-0.6B` | 0.6 B | Default, fastest |
| `LiquidAI/LFM2-350M` | 0.35 B | Smallest, for slow machines |
| `LiquidAI/LFM2-700M` | 0.7 B | |
| `LiquidAI/LFM2-1.2B` | 1.2 B | Built for on-device use, good quality for its size |
| `Qwen/Qwen3-1.7B` | 1.7 B | Same family as the default, better answers |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 1.7 B | |

- **Chat models only:** the prompt is built with the tokenizer's chat
  template, so a base model without one fails. Use the instruct variant.
- **Model-specific options:** `enable_thinking=False` is only read by Qwen3's
  template and ignored by the others. The `<think>` cleanup does nothing for
  models that do not produce it.
- **Memory and speed:** weights are loaded in `float32`, about 4 bytes per
  parameter: a 1.2 B model needs ~5 GB of RAM and is about twice as slow as
  the default.
- **Disk:** each model is downloaded once into `.cache/huggingface`, from
  ~0.7 GB (LFM2-350M) to ~3.5 GB (1.7 B models).
- **Gated models** (Llama, Gemma) also work, but need a Hugging Face account
  and `huggingface-cli login` first.

## Performance analysis

Measured on the public datasets with the provided moulinette
(`--k 10 --max_context_length 2000`), default chunk size 2000.

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Required @5 |
|---|---|---|---|---|---|
| Docs (100 questions) | 0.61 | 0.77 | **0.83** | 0.85 | 0.80 |
| Code (99 questions) | 0.35 | 0.54 | **0.58** | 0.66 | 0.50 |

Effect of indexing the file path (recall@5):

| Variant | Docs | Code |
|---|---|---|
| Chunk text only | 0.80 | 0.55 |
| File path + chunk text | **0.83** | **0.58** |

The file path improves recall@1 to @5 on both datasets, at the cost of a
slightly lower docs recall@10 (0.88 → 0.85).

Other experiments (not kept in the final version, for simplicity):

| Experiment | Result |
|---|---|
| Splitting `snake_case` / `CamelCase` identifiers into parts | Code recall@5 up to 0.70 |
| Same + Snowball stemming | Code recall@5 up to 0.85 |
| AST-based Python chunker (one chunk per function / class / method) | Code recall@5 0.64 |
| Chunk sizes 500–1500 instead of 2000 | ±0.03, no clear gain |
| BM25 `k1` / `b` tuning | ±0.01, within noise |

Speed (CPU, 14,543 chunks from 1,941 files):

| Step | Time | Limit |
|---|---|---|
| `index` | ~4 s | 5 min |
| `search_dataset`, 100 questions | < 1 s | 90 s for 200 |
| `answer`, one question | ~10 s | – |

Code questions are harder than docs questions: they often describe behaviour
in plain English, while the code uses identifiers (`load_lora_adapter`,
`LoRAConfig`) that a word-level tokenizer keeps as single tokens.

## Design decisions

- **BM25 over TF-IDF:** term saturation and length normalisation give better
  rankings on chunks of different sizes, and `bm25s` scores a whole batch of
  queries in milliseconds.
- **Lexical retrieval only:** exact identifiers and option names are frequent
  in questions about a codebase, and BM25 needs no model, no GPU and indexes
  in seconds.
- **Spans, not text, as the result:** the grader compares file paths and
  character ranges, so every step (reading, chunking, verification, re-reading)
  is built to keep offsets exact.
- **Separate index files:** `chunks.jsonl` line *i* is BM25 document *i*. On
  load, the retriever checks both have the same size and asks to rebuild
  otherwise.
- **Lazy imports:** `torch` and `transformers` are only imported by the answer
  commands, so `search` starts fast.
- **Error handling:** every command is wrapped by one decorator that turns
  exceptions into a short message and exit code 1. Arguments (`k`, paths,
  chunk size, empty queries) are validated before any work is done, and JSON
  inputs are validated by pydantic.
- **Reproducibility:** files are indexed in sorted order and generation is
  greedy, so the same input always gives the same output.

## Challenges faced

- **Character offsets:** reading files in text mode silently converts `\r\n`
  to `\n` and shifts every offset after it. Fixed with `newline=""` everywhere
  files are read.
- **Wrong start indices from the splitter:** repeated text (identical imports,
  boilerplate) can make `str.find` return the wrong position. Solved by
  verifying every span against the original content.
- **Vocabulary mismatch:** questions paraphrase, the code uses identifiers.
  Indexing the file path was the simplest improvement; identifier splitting
  and stemming were tested (see above).
- **Stale index:** an index built by an older version gave misleadingly low
  scores. The index must be rebuilt after any change to chunking or
  tokenization.
- **Small model:** Qwen3-0.6B tends to repeat itself or answer without
  context. Handled with a repetition penalty, a strict system prompt and no
  model call when no source is found.

## Resources

- [vLLM documentation](https://docs.vllm.ai/)
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020)
- Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009), and [Okapi BM25 on Wikipedia](https://en.wikipedia.org/wiki/Okapi_BM25)
- [bm25s](https://github.com/xhluca/bm25s) documentation
- [LangChain text splitters](https://python.langchain.com/docs/concepts/text_splitters/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers) and the [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Python Fire](https://github.com/google/python-fire), [pydantic](https://docs.pydantic.dev/), [uv](https://docs.astral.sh/uv/)

### AI usage

Claude (Anthropic) was used as an assistant during this project for:

- refactoring: shortening docstrings and simplifying type hints,
- implementing the `evaluate` command (IoU matching and recall@k) and checking
  it against the moulinette,
- running retrieval experiments (file path indexing, identifier splitting,
  stemming, AST chunking, chunk sizes, BM25 parameters),
- explaining concepts (BM25, recall@k, IoU, AST, RAG) and reviewing the
  project against the subject,
- drafting this README.

All generated code was reviewed, tested and is understood by the author.
