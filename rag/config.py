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
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
# Public demo mode: on by default when the hosted Groq backend is used. Set PUBLIC_DEMO=0 to turn it off.
PUBLIC_DEMO = os.getenv("PUBLIC_DEMO", "1" if LLM_BACKEND == "groq" else "0") == "1"
SESSION_QUESTIONS_PER_HOUR = int(os.getenv("SESSION_QUESTIONS_PER_HOUR", 20))
GLOBAL_QUESTIONS_PER_MINUTE = int(os.getenv("GLOBAL_QUESTIONS_PER_MINUTE", 10))
GLOBAL_QUESTIONS_PER_DAY = int(os.getenv("GLOBAL_QUESTIONS_PER_DAY", 400))
MAX_UPLOADS_PER_SESSION = int(os.getenv("MAX_UPLOADS_PER_SESSION", 3))
MAX_UPLOAD_SOURCES = int(os.getenv("MAX_UPLOAD_SOURCES", 20))  # across all visitors; oldest is dropped
MAX_TOP_K = 6 if PUBLIC_DEMO else 10
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", 1200))
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", 180))

# Input limits
MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", 1500))
MAX_FILE_MB = float(os.getenv("MAX_FILE_MB", 5 if PUBLIC_DEMO else 25))
MAX_PAGES = int(os.getenv("MAX_PAGES", 150))
