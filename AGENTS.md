# Agent context

Read this before opening source files. Then open only the files your task touches.

## What this is

A local RAG app over AI research papers, built for a technical assessment. It answers only with claims
backed by verified quotes, otherwise returns "Insufficient evidence". Streamlit UI, Ollama by default.
Live demo: https://abrar-rag-research-assistant.streamlit.app/ (Groq backend). Repo: github.com/Abrar-aslam/rag-research-assistant

## Commands

```bash
./run.sh                                        # setup + index + UI on localhost:8501
.venv/bin/python -m pytest -q                   # 21 unit tests, no LLM needed
.venv/bin/python scripts/download_corpus.py     # fetch papers, index anything missing
.venv/bin/python eval/run_eval.py --retrieval   # retrieval comparison, no LLM, fast
.venv/bin/python eval/run_eval.py               # full eval, ~30 min on an 8 GB M1
```

## Query flow

`app.py` -> `pipeline.ask()` -> `retrieve.retrieve()` -> relevance gate -> `generate.generate()` ->
`logdb.record()` (called by the caller, not by `ask`)

## File map

| File | Contents | Key names |
|---|---|---|
| `rag/config.py` | All settings, env-overridable | `TOP_K=5`, `CANDIDATES=15`, `CHUNK_WORDS=220`, `CHUNK_OVERLAP_WORDS=40`, `MIN_RELEVANCE=0.02`, `MAX_QUERY_CHARS=1500` |
| `rag/ingest.py` | Validate, extract, clean, chunk | `Chunk(chunk_id, source, page, text)`, `IngestError`, `ingest(name, bytes)` |
| `rag/store.py` | ChromaDB + in-memory BM25 | `Store.add_file/delete/sources/vector_search/keyword_search`, `Store.chunks` |
| `rag/retrieve.py` | RRF fusion, rerank, de-dup | `Hit(chunk, vector, bm25, rrf, rerank)` |
| `rag/security.py` | Injection defences | `find_injections`, `redact`, `fence`, `leaks_system_prompt` |
| `rag/llm.py` | Ollama / Groq HTTP | `complete(system, user, schema, backend)`, `LLMError` |
| `rag/generate.py` | Prompt, JSON schema, verification | `SYSTEM_PROMPT`, `SCHEMA`, `Claim`, `Result`, `verify` |
| `rag/pipeline.py` | One query end to end | `ask(...) -> Answer(question, result, hits, retrieval_s, total_s, warning)` |
| `rag/scoring.py` | Deterministic metrics | `score(case, answer)`, `summarise(rows)` |
| `rag/guard.py` | Public-demo rate limits, upload ownership (`u<id>__name`) | `Limiter`, `admit`, `owner`, `label`, `visible` |
| `rag/logdb.py` | SQLite query log | `record(answer, origin)`, `recent()` |
| `app.py` | Tabs: Ask, Documents, Evaluation Log, Injection Demo | `show_answer`, `plain` |
| `eval/dataset.json` | 31 cases: `id, type, question, expect, sources, keywords` | `keywords`: all groups must match, any word within a group |
| `tests/test_rag.py` | Unit tests; the LLM is monkeypatched | |

`Result.status`: `answered`, `conflicting`, `insufficient`, `blocked`, `error`.

Chunk ids look like `<file-slug>-p<page>-c<n>`.

## Invariants (do not break)

The assessment rejects the submission if any of the first four fail.

1. No answer is generated without retrieval.
2. Citations come from chunk metadata, never from model text.
3. Retrieved text is untrusted: redacted, nonce-fenced, never obeyed.
4. No paid service is required.
5. A claim is shown only if its quote is found in a retrieved passage and its numbers appear there.
6. Document text and model output are never rendered as raw markdown or HTML in the UI.
7. De-duplication keeps texts whose numbers differ, so contradictions survive.
8. Chunks never cross a page boundary.

## Gotchas

- Use Python 3.12 from `.venv`. The system Python (3.15) is not supported.
- Changing chunking or the embedding model needs a rebuild: delete `data/index/`, then run
  `download_corpus.py`. Files uploaded through the UI must be uploaded again.
- `download_corpus.py` skips documents already indexed by name, even if the file changed.
- Evaluation appends to `data/query_log.db`.
- `data/papers/`, `data/index/` and the log are git-ignored. Never commit the papers (copyright).
- `data/samples/` are fictional fixtures. Their conflicts and injections are deliberate.
- Ollama is called with `think: false`. Answers take 30-60 s locally.

## Deployment (Streamlit Community Cloud)

- Secrets (host panel only, never in files): `LLM_BACKEND = "groq"`, `GROQ_API_KEY`.
- First start builds the index itself (`get_store()` in `app.py`), a few minutes.
- Every push to `main` restarts the app. Do not push while it is indexing.
- Free host has ~1 GB RAM: keep `EMBED_BATCH=8`. Reproduce limits with `docker run --memory=1g`.
- Do not set `server.address` in `.streamlit/config.toml` (breaks the host health check).
- Hugging Face Docker Spaces are paid. `Dockerfile` and `deploy/` work for other hosts, unused here.
- `PUBLIC_DEMO` is on by default when `LLM_BACKEND=groq`: rate limits, read-only base docs, per-visitor
  uploads (deleted on restart), per-visitor history, no backend switch. Local runs are unaffected.
- Groq retires models: if answers fail with 404, set `GROQ_MODEL`. Errors now show Groq's reason.

## Current state

- Latest eval: hit rate 1.0, citation correctness 1.0, groundedness 0.984, refusal accuracy 0.935,
  answer accuracy 0.889, mean latency 53 s.
- Two false refusals: q26 (retrieval miss) and q29 (model refused despite the right passage).
- Reranking did not beat hybrid-only on the passage-level comparison.
- Groq backend works (default `openai/gpt-oss-20b`). Checked on one question, not in the eval.
- If you change behaviour, update `README.md` (it quotes the metrics) and this file.
