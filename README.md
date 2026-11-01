*This project has been created as part of the 42 curriculum by jawosylu.*

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about the
[vLLM](https://github.com/vllm-project/vllm) codebase (v0.10.1).

The repository is split into chunks and indexed twice: with **BM25** (lexical)
and with **sentence embeddings** (semantic). For a question, the system returns
the most relevant **source locations** (file path and character span), found
by BM25, by embeddings or by both fused together, then passes their text to
**Qwen/Qwen3-0.6B**, which writes an answer grounded in those snippets.
Retrieval quality is measured with **recall@k** against a ground-truth dataset.

Everything runs locally on a CPU: no API, no GPU.

All five bonuses are implemented: semantic embeddings, hybrid retrieval,
incremental indexing, caching and a local HTTP API.

## Instructions

### Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- ~2 GB of free disk space (CPU PyTorch, the Qwen and MiniLM model weights)

### Installation

```sh
make install          # uv sync
```

All downloads stay inside the repository: Python packages in `.cache/uv`,
the models in `.cache/huggingface` (MiniLM on the first `index`, Qwen on the
first `answer` call).

### Usage

Every command is run as `uv run python -m src <command> [options]`, or through
the Makefile with `make run ARGS="<command> [options]"`.

| Command | Description |
|---|---|
| `index [--max_chunk_size 2000] [--full] [--noembed]` | Chunk `data/raw/` and save the index to `data/processed/`, only re-indexing changed files |
| `search <query> [--k 10]` | Print the top-k sources for one question |
| `search_dataset --dataset_path <file> --save_directory <dir> [--k 10]` | Search every question of a dataset, write `StudentSearchResults` |
| `answer <query> [--k 10]` | Retrieve sources and generate an answer for one question |
| `answer_dataset --student_search_results_path <file> --save_directory <dir>` | Generate answers for saved search results, write `StudentSearchResultsAndAnswer` |
| `evaluate --student_search_results_path <file> --dataset_path <file>` | Print recall@1/3/5/10 against a ground-truth dataset |
| `serve [--port 8080]` | Start the local HTTP API, see [Local HTTP API](#local-http-api) |

Optional options:

- `--method bm25|semantic|hybrid` (`search`, `search_dataset`, `answer`,
  default `bm25`), see [Retrieval method](#retrieval-method),
- `--index_dir` (all index, search and answer commands), `--raw_dir`
  (`index`),
- `--model_name` (answer commands and `serve`, default `Qwen/Qwen3-0.6B`, see
  [Other LLM models](#other-llm-models)),
- `--full` (`index`): ignore the existing index and rebuild everything,
- `--noembed` (`index`): BM25 only, no semantic index (much faster).

### Makefile

| Rule | Action |
|---|---|
| `install` | Install the dependencies with uv |
| `run` | Run the CLI with `ARGS` |
| `debug` | Run the CLI under `pdb` |
| `index` | Index `data/raw/` into `data/processed/`, BM25 only (`--noembed`) |
| `index_embed` | Same with embeddings, needed for `METHOD=semantic` / `hybrid` |
| `search` / `answer` | Search / answer `QUERY` |
| `search_dataset` | Search the public `DATASET`, save to `data/output/search_results/` |
| `evaluate` | Recall@k of those search results against the answered dataset |
| `answer_dataset` | Answer those search results, save to `data/output/search_results_and_answer/` |
| `serve` | Start the local HTTP API |
| `clean` | Remove `__pycache__` and `.mypy_cache` |
| `fclean` | `clean` + remove `.venv`, `.cache`, the index and the outputs |
| `lint` | `flake8` + `mypy` with the required flags (set in `pyproject.toml`) |
| `lint-strict` | `flake8` + `mypy --strict` |

The shortcut rules read these variables (defaults in brackets): `QUERY`,
`K` (`10`), `METHOD` (`bm25`), `DATASET` (`docs` or `code`), and `ARGS` for
any other option.

```sh
make index
make search_dataset DATASET=code
make evaluate DATASET=code
make search QUERY="How do I enable prefix caching?" K=5
```

## Example usage

```sh
# 1. Build the index (later runs only re-index changed files)
uv run python -m src index --max_chunk_size 2000

# 2. Search one question
uv run python -m src search "How do I load a LoRA adapter at runtime?" --k 5

# 3. Search a whole dataset, here with hybrid retrieval
uv run python -m src search_dataset \
    --dataset_path data/datasets_public/public/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results/UnansweredQuestions \
    --k 10 --method hybrid

# 4. Measure recall@k
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json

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

## System architecture

```
                 ┌──────────────────── index ────────────────────┐
data/raw ──▶ loader ──▶ sha256 per file ──▶ changed? ──yes──▶ chunkers ─┐
                                               │                         │
                                               no: reuse old chunks ─────┤
                                                                         ▼
                        data/processed/ ◀── BM25 (all chunks) + MiniLM (new chunks only)
                        ├─ bm25/            ├─ embeddings.npy
                        ├─ chunks.jsonl     ├─ meta.json (+ file hashes)
                        └─ query_cache.json

                 ┌──────────────────── search ───────────────────┐
question ──▶ cache? ──no──▶ BM25 top-k ─────────┐
                 │          MiniLM cosine top-k ─┴─▶ RRF (hybrid) ──▶ chunk ids
                 yes ─────────────────────────────────────────────────▶ chunk ids ──▶ MinimalSource list

                 ┌──────────────────── answer ───────────────────┐
sources ──▶ re-read spans ──▶ token budget ──▶ prompt ──▶ Qwen3-0.6B ──▶ answer
```

| Module | Role |
|---|---|
| `src/ingest/loader.py` | Finds `.py` and `.md` files, reads them with exact offsets |
| `src/ingest/python_chunker.py`, `markdown_chunker.py` | One chunking strategy per file type |
| `src/ingest/splitting.py` | Shared splitter setup and span verification |
| `src/indexer.py` | Incremental indexing: hashes files, reuses unchanged chunks and vectors, builds and saves BM25 and embeddings |
| `src/retrieval/tokenizer.py` | The single tokenizer used for indexing and search |
| `src/retrieval/embedder.py` | Loads MiniLM and turns texts into unit vectors |
| `src/retrieval/retriever.py` | Loads the index, runs BM25, semantic or hybrid search, caches query results |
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

Three methods, chosen with `--method` (CLI) or `"method"` (API):

| Method | How | Strength |
|---|---|---|
| `bm25` (default) | lexical, shared words | exact identifiers and option names, instant |
| `semantic` | cosine similarity of MiniLM embeddings | paraphrases, synonyms |
| `hybrid` | both rankings fused with RRF | best recall, see [Performance analysis](#performance-analysis) |

### BM25 (lexical)

[bm25s](https://github.com/xhluca/bm25s) ranks chunks by the query tokens they
contain:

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

### Semantic (bonus)

Each chunk (with its file path, like for BM25) is embedded with
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
a 22 M parameter model that runs on a CPU, into a 384-dimensional vector.

- Vectors are normalised to length 1, so the cosine similarity of a question
  with **every** chunk is a single matrix product
  (`queries @ embeddings.T`).
- `np.argpartition` picks the k best without sorting all 14,543 scores, then
  only those k are sorted.
- The matrix is saved as `embeddings.npy`, row *i* = chunk *i*.
- The model is loaded on the first semantic search only, so BM25 searches
  never pay for it.

### Hybrid (bonus)

BM25 scores and cosine similarities are on different scales and cannot be
added. **Reciprocal Rank Fusion** only uses the ranks: every list gives each
chunk `1 / (60 + rank)`, and the chunks with the largest sum win.

- A chunk ranked well by both methods beats one ranked first by only one.
- Each method contributes `max(3k, 50)` candidates, so the two lists overlap.

## Incremental indexing (bonus)

`index` only re-chunks and re-embeds the files that changed since the last
run. Embedding is by far the slowest step, so this turns minutes into seconds.

1. Every file is hashed (sha256 of its content). The hashes are saved in
   `meta.json`.
2. On the next run, a file with the same hash keeps its chunks and embedding
   rows from the previous index. A new or changed file is chunked again, and
   only its chunks go through MiniLM.
3. Deleted files are simply not carried over.
4. **BM25 is always rebuilt** from all chunks: the IDF of a word depends on
   every chunk, so one new file changes every score. It takes a few seconds.
5. If nothing changed, nothing is written and the query cache is kept.

The previous index is only reused if it was built with the same
`--max_chunk_size` and the same embedding model, otherwise everything is
rebuilt. `meta.json` is deleted first and written last, so an interrupted run
also forces a full rebuild. `--full` forces it manually, which is needed after
changing the chunker or the tokenizer (file hashes cannot see code changes).

```
$ make run ARGS="index"            # after editing docs/features/lora.md
Indexed 14543 chunks from 1941 files: 1 new or changed, 1940 unchanged, 0 removed.
  re-indexed data/raw/vllm-0.10.1/docs/features/lora.md
Embedded 15 of 14543 chunks, the others were reused.
```

## Caching (bonus)

- **Index:** everything that is slow to compute is saved once in
  `data/processed/` (BM25 matrix, chunks, embeddings) and only loaded at
  startup. Heavy libraries (`torch`, `transformers`, `sentence-transformers`)
  are imported lazily, so a BM25 `search` starts in ~0.7 s.
- **Query results:** each result is stored as chunk ids in
  `query_cache.json`, under the key `method:k:query`. A repeated question is
  answered without running BM25 or MiniLM, and the cache survives restarts.
- **Invalidation:** the cache is deleted whenever the index changes, since
  chunk ids shift. Broken entries (unknown ids, unreadable file) are ignored
  and searched again.
- **Thread safety:** the HTTP API searches from several threads, so cache
  lookups and writes happen under a lock.

## Local HTTP API (bonus)

The `serve` command exposes search and answering over HTTP, so the system can
be used by any program, not only through the CLI.

```sh
uv run python -m src serve --port 8080     # or: make run ARGS="serve"
```

The server only listens on `127.0.0.1`. The index is loaded once at startup
(a missing index fails before the server starts), the models on first use, and
everything stays in memory for every following request.

| Endpoint | Body | Response |
|---|---|---|
| `POST /search` | `{"query": str, "k": int = 10, "method": "bm25" \| "semantic" \| "hybrid" = "bm25"}` | `MinimalSearchResults` |
| `POST /answer` | same as `/search` | `MinimalAnswer` |

```sh
curl -X POST localhost:8080/search -H "Content-Type: application/json" \
     -d '{"query": "How do I load a LoRA adapter at runtime?", "k": 3, "method": "hybrid"}'
```

Interactive documentation, where every endpoint can be tried from the
browser, is generated at `http://127.0.0.1:8080/docs`.

- **Validation:** an empty query, a non-integer or non-positive `k`, an
  unknown method or broken JSON is rejected with `422`, before any search
  runs.
- **Errors:** a model that cannot be loaded, or a semantic search on an index
  without embeddings, returns `503` with the error message; BM25 `/search`
  keeps working.
- **Concurrency:** searches run in parallel (tested with 40 simultaneous
  requests); answers are generated one at a time, since parallel generation
  on a CPU is not faster.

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

Measured on the public datasets with `search_dataset --k 10` and `evaluate`,
default chunk size 2000.

### Retrieval methods

| Method | Docs R@1 | Docs R@3 | Docs R@5 | Docs R@10 | Code R@1 | Code R@3 | Code R@5 | Code R@10 |
|---|---|---|---|---|---|---|---|---|
| `bm25` | **0.61** | **0.77** | **0.83** | 0.85 | **0.35** | 0.54 | 0.58 | 0.66 |
| `semantic` | 0.40 | 0.56 | 0.67 | 0.72 | 0.25 | 0.38 | 0.44 | 0.54 |
| `hybrid` | 0.55 | 0.76 | **0.83** | **0.90** | 0.34 | **0.59** | **0.67** | **0.74** |
| *required @5* | | | *0.80* | | | | *0.50* | |

- **Semantic alone is worse than BM25.** MiniLM was trained on natural
  language, not on code; it also only reads the first 256 tokens of a chunk,
  and many questions name exact identifiers that only BM25 matches.
- **Hybrid is still the best**, especially on code (recall@5 +0.09,
  recall@10 +0.08): the two methods make different mistakes, so the right
  chunk is often near the top of at least one list.
- BM25 stays the default: it is already above the required recall, needs no
  model and answers in milliseconds.

### Indexing the file path (BM25, recall@5)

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
| Chunk sizes 500–1500 instead of 2000 | ±0.03, no clear gain |
| BM25 `k1` / `b` tuning | ±0.01, within noise |

### Speed

CPU, 14,543 chunks from 1,941 files. The embedding timings were measured on a
heavily loaded machine (another job using most cores) and are an upper bound.

| Step | Time | Limit |
|---|---|---|
| `index --noembed` (BM25 only) | ~4 s | 5 min |
| `index`, first run (BM25 + embeddings) | ~11 min (loaded machine) | 5 min |
| `index`, one file changed | ~13 s | – |
| `index`, nothing changed | ~2.5 s | – |
| `search_dataset` `bm25`, 100 questions | < 1 s | 90 s for 200 |
| `search_dataset` `hybrid`, 100 questions | ~10 s | 90 s for 200 |
| `search_dataset`, repeated (query cache) | ~0.7 s | – |
| `answer`, one question | ~10 s | – |

Code questions are harder than docs questions: they often describe behaviour
in plain English, while the code uses identifiers (`load_lora_adapter`,
`LoRAConfig`) that a word-level tokenizer keeps as single tokens.

## Design decisions

- **BM25 over TF-IDF:** term saturation and length normalisation give better
  rankings on chunks of different sizes, and `bm25s` scores a whole batch of
  queries in milliseconds.
- **BM25 as default, embeddings as an option:** exact identifiers and option
  names are frequent in questions about a codebase, and BM25 needs no model.
  Embeddings and hybrid search are available with `--method` when recall
  matters more than speed.
- **RRF instead of score averaging:** BM25 scores are unbounded, cosine
  similarities lie in [-1, 1]. Ranks need no normalisation.
- **No vector database:** 14,543 × 384 floats are 22 MB. A numpy matrix
  product over all of them takes milliseconds, so ChromaDB or FAISS would only
  add a dependency.
- **Spans, not text, as the result:** the grader compares file paths and
  character ranges, so every step (reading, chunking, verification, re-reading)
  is built to keep offsets exact.
- **Separate index files:** line *i* of `chunks.jsonl`, document *i* in BM25
  and row *i* of `embeddings.npy` are the same chunk. On load, the retriever
  checks that the sizes match and asks to rebuild otherwise.
- **Content hashes for incremental indexing:** a hash only changes when the
  content does; a modification time also changes on `touch` or `git checkout`.
- **Lazy imports:** `torch`, `transformers` and `sentence-transformers` are
  only imported when a model is needed, so `search` starts fast.
- **Error handling:** every command is wrapped by one decorator that turns
  exceptions into a short message and exit code 1. Arguments (`k`, paths,
  chunk size, method, empty queries) are validated before any work is done,
  and JSON inputs are validated by pydantic.
- **Reproducibility:** files are indexed in sorted order and generation is
  greedy, so the same input always gives the same output. An incremental
  index gives the same chunks as a full rebuild.

## Challenges faced

- **Character offsets:** reading files in text mode silently converts `\r\n`
  to `\n` and shifts every offset after it. Fixed with `newline=""` everywhere
  files are read.
- **Wrong start indices from the splitter:** repeated text (identical imports,
  boilerplate) can make `str.find` return the wrong position. Solved by
  verifying every span against the original content.
- **Vocabulary mismatch:** questions paraphrase, the code uses identifiers.
  Indexing the file path was the simplest improvement; identifier splitting
  and stemming were tested (see above), hybrid retrieval helps the most.
- **Stale index:** an index built by an older version gave misleadingly low
  scores. The index must be rebuilt (`--full`) after any change to chunking
  or tokenization.
- **Model cache location:** `huggingface_hub` reads `HF_HOME` once, when it is
  imported. Importing `sentence-transformers` at the top of a module made it
  download into `~/.cache` before the project could set the variable. Fixed by
  setting `HF_HOME` first and importing model libraries lazily.
- **Shared state in the API:** parallel requests wrote the query cache at the
  same time. Fixed with a lock in the retriever.
- **Small model:** Qwen3-0.6B tends to repeat itself or answer without
  context. Handled with a repetition penalty, a strict system prompt and no
  model call when no source is found.

## Resources

- [vLLM documentation](https://docs.vllm.ai/)
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020)
- Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009), and [Okapi BM25 on Wikipedia](https://en.wikipedia.org/wiki/Okapi_BM25)
- Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods* (SIGIR 2009)
- Reimers & Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) (2019), and the [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [bm25s](https://github.com/xhluca/bm25s) documentation
- [LangChain text splitters](https://python.langchain.com/docs/concepts/text_splitters/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers) and the [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Python Fire](https://github.com/google/python-fire), [pydantic](https://docs.pydantic.dev/), [FastAPI](https://fastapi.tiangolo.com/), [uv](https://docs.astral.sh/uv/)

### AI usage

Claude (Anthropic) was used as an assistant during this project for:

- refactoring: shortening docstrings and simplifying type hints,
- implementing the `evaluate` command (IoU matching and recall@k) and checking
  it against the moulinette,
- reviewing the code for bugs and fixing them (lazy model imports for the
  Hugging Face cache location, thread-safe query cache, validation of cached
  ids),
- running retrieval experiments (file path indexing, identifier splitting,
  stemming, chunk sizes, BM25 parameters) and measuring the
  three retrieval methods,
- explaining concepts (BM25, recall@k, IoU, RAG, RRF) and reviewing the
  project against the subject,
- drafting this README.

All generated code was reviewed, tested and is understood by the author.
