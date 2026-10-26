"""Default values and file names."""

DEFAULT_RAW_DIR = "data/raw"
DEFAULT_INDEX_DIR = "data/processed"
DEFAULT_MAX_CHUNK_SIZE = 2000
MAX_CHUNK_SIZE_LIMIT = 2000
DEFAULT_K = 10
DEFAULT_PORT = 8080

CHUNKS_FILE = "chunks.jsonl"
META_FILE = "meta.json"
BM25_DIR = "bm25"
EMBEDDINGS_FILE = "embeddings.npy"
QUERY_CACHE_FILE = "query_cache.json"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_BATCH_SIZE = 64

# Reciprocal Rank Fusion: damping constant and min candidates per list
RRF_C = 60
RRF_POOL = 50
