"""Central settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", ROOT / "data"))
PAPERS_DIR = DATA_DIR / "papers"
SAMPLES_DIR = ROOT / "data" / "samples"
INDEX_DIR = DATA_DIR / "index"
LOG_DB = DATA_DIR / "query_log.db"

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")

# Chunking (in words; ~1.3 tokens per word keeps a chunk under bge-small's 512-token limit)
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", 220))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", 40))

# Retrieval
TOP_K = int(os.getenv("TOP_K", 5))
CANDIDATES = int(os.getenv("CANDIDATES", 15))  # per retriever, before fusion
RRF_K = 60
DUPLICATE_JACCARD = 0.85
# Refuse before calling the LLM when the best reranker probability is below this.
EMBED_BATCH = int(os.getenv("EMBED_BATCH", 8))
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", 0.02))

# Generation
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")  # "ollama" or "groq"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", 180))

# Input limits
MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", 1500))
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", 25))
