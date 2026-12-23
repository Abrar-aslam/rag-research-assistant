# Hugging Face Spaces (Docker) image. The knowledge base is built at image build time.
FROM python:3.12-slim

RUN useradd -m -u 1000 user && mkdir -p /home/user/app && chown -R user:user /home/user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    FASTEMBED_CACHE_PATH=/home/user/app/.fastembed \
    LLM_BACKEND=groq \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
USER user
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

# Download the papers, build the index, and cache the reranker model.
RUN python scripts/download_corpus.py && \
    python -c "from rag.retrieve import reranker; reranker()"

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.enableCORS=false", "--server.enableXsrfProtection=false", "--server.headless=true"]
