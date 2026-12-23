#!/usr/bin/env bash
# One command: set up the environment, build the index and start the UI.
set -euo pipefail
cd "$(dirname "$0")"

BACKEND="${LLM_BACKEND:-ollama}"
MODEL="${OLLAMA_MODEL:-qwen3.5:4b}"
URL="${OLLAMA_URL:-http://localhost:11434}"

if [ "$BACKEND" = "ollama" ]; then
  command -v ollama >/dev/null || { echo "Install Ollama from https://ollama.com, or set LLM_BACKEND=groq and GROQ_API_KEY."; exit 1; }
  if ! curl -sf "$URL/api/tags" >/dev/null; then
    echo "Starting Ollama..."
    ollama serve >/dev/null 2>&1 &
    sleep 5
  fi
  ollama show "$MODEL" >/dev/null 2>&1 || ollama pull "$MODEL"
fi

if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.12 .venv
  else
    PY=$(command -v python3.12 || command -v python3.11 || command -v python3.13 || true)
    [ -n "$PY" ] || { echo "Python 3.11-3.13 or uv is required."; exit 1; }
    "$PY" -m venv .venv
  fi
fi

if command -v uv >/dev/null; then
  uv pip install -q --python .venv/bin/python -r requirements.txt
else
  .venv/bin/python -m pip install -q -r requirements.txt
fi

.venv/bin/python scripts/download_corpus.py
exec .venv/bin/python -m streamlit run app.py --server.address localhost
