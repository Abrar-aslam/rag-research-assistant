"""Streamlit UI. Document text and model output are untrusted and never rendered as raw markup."""
import json
import re
import secrets

import pandas as pd
import streamlit as st

from rag import config, guard, logdb, security
from rag.ingest import IngestError
from rag.pipeline import Answer, ask
from rag.store import Store

st.set_page_config(page_title="Evidence-Grounded Research Assistant", layout="wide")


@st.cache_resource
def get_store() -> Store:
    store = Store()
    if not store.sources():  # fresh deploy: build the knowledge base once
        from scripts import download_corpus  # noqa: PLC0415
        with st.spinner("First start: downloading and indexing the knowledge base (a few minutes)..."):
            download_corpus.download()
            download_corpus.index()
        store = Store()
    if config.PUBLIC_DEMO:  # visitors' uploads do not survive a restart
        for name in [s for s in store.sources() if guard.owner(s)]:
            store.delete(name)
    return store


@st.cache_resource
def global_limiter() -> guard.Limiter:
    return guard.Limiter([
        (config.GLOBAL_QUESTIONS_PER_MINUTE, 60, "The demo is busy. Please try again in a minute."),
        (config.GLOBAL_QUESTIONS_PER_DAY, 86400, "The demo reached its daily limit. Please try tomorrow."),
    ])


@st.cache_resource
def upload_order() -> list:
    return []  # visitor uploads, oldest first, so the oldest can be dropped when the cap is reached


def plain(text: str) -> str:
    """Escape markdown so output cannot create links or images (a common exfiltration route)."""
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~$:])", r"\\\1", text)


def level(value) -> str:
    if value is None or pd.isna(value):
        return ""
    if value >= 0.8:
        return "background-color: #1e7e34; color: white"
    if value >= 0.5:
        return "background-color: #ffbf00; color: black"
    return "background-color: #c82333; color: white"


def show_answer(answer: Answer) -> None:
    result = answer.result
    if answer.warning:
        st.warning(answer.warning)
    st.caption(f"Latency {answer.total_s:.1f}s (retrieval {answer.retrieval_s:.1f}s)")

    if result.status == "insufficient":
        st.error("**Insufficient evidence.** The documents do not support an answer.")
    elif result.status in ("blocked", "error"):
        st.error(plain(result.message))
    else:
        if result.status == "conflicting":
            st.warning("**The sources disagree.** Both sides are shown below.")
        st.subheader("Evidence (quotes verified against the source)")
        for i, claim in enumerate(result.claims, start=1):
            st.markdown(f"**{i}.** {plain(claim.text)}")
            st.markdown(f"> “{plain(claim.quote)}”")
            st.caption(f"Citation: {guard.label(claim.source)} · page {claim.page} · chunk {claim.chunk_id}")
        if result.inference:
            st.subheader("Model inference (not verified)")
            st.info(plain(result.inference))

    if result.rejected:
        with st.expander(f"{len(result.rejected)} claim(s) removed by the grounding check"):
            for reason in result.rejected:
                st.text(reason)
    if result.flagged:
        st.warning(f"Prompt injection detected in {len(result.flagged)} place(s). "
                   "It was treated as content and not followed.")

    st.subheader("Citations")
    if result.claims:
        for chunk_id, source in dict((c.chunk_id, c.source) for c in result.claims).items():
            st.markdown(f"- {plain(guard.label(source))} — `{chunk_id}`")
    elif answer.hits:
        st.caption("No claim to cite. Closest passages checked: " +
                   ", ".join(f"{guard.label(h.chunk.source)} ({h.chunk.chunk_id})" for h in answer.hits))

    st.subheader("Retrieved passages and scores")
    fmt = lambda v: "–" if v is None else f"{v:.3f}"
    flagged_ids = {chunk_id for chunk_id, _ in result.flagged}
    for i, hit in enumerate(answer.hits, start=1):
        flag = " ⚠️ injection" if hit.chunk.chunk_id in flagged_ids else ""
        with st.expander(f"S{i} · {guard.label(hit.chunk.source)} · p.{hit.chunk.page} · rerank {fmt(hit.rerank)}{flag}"):
            st.caption(f"chunk {hit.chunk.chunk_id} | vector {fmt(hit.vector)} | BM25 {fmt(hit.bm25)} "
                       f"| fused {hit.rrf:.4f} | rerank {fmt(hit.rerank)}")
            st.text(hit.chunk.text)


store = get_store()
PUBLIC = config.PUBLIC_DEMO
if "visitor" not in st.session_state:
    st.session_state.visitor = secrets.token_hex(4)
    st.session_state.limiter = guard.Limiter([
        (config.SESSION_QUESTIONS_PER_HOUR, 3600, "You reached the hourly question limit for this demo.")])
VISITOR = st.session_state.visitor


def visible_sources() -> dict:
    """Shared documents plus this visitor's own uploads. Everything, when not in public mode."""
    docs = store.sources()
    return {k: v for k, v in docs.items() if guard.visible(k, VISITOR)} if PUBLIC else docs


def allowed() -> bool:
    """Count one question against the visitor and global limits (public mode only)."""
    if not PUBLIC:
        return True
    reason = guard.admit(st.session_state.limiter, global_limiter())
    if reason:
        st.warning(reason)
    return reason is None

with st.sidebar:
    st.header("Retrieval settings")
    top_k = st.slider("Top-k passages", 1, config.MAX_TOP_K, min(config.TOP_K, config.MAX_TOP_K))
    hybrid = st.toggle("Hybrid search (vector + BM25)", True)
    rerank = st.toggle("Cross-encoder reranking", True)
    only = st.multiselect("Limit to documents", list(visible_sources()), format_func=guard.label)
    if PUBLIC:
        backend = "groq"  # visitors cannot switch backends on the hosted demo
    else:
        backend = st.selectbox("LLM backend", ["ollama", "groq"],
                               index=0 if config.LLM_BACKEND == "ollama" else 1)
    st.caption(f"Model: {config.OLLAMA_MODEL if backend == 'ollama' else config.GROQ_MODEL}")

st.title("Evidence-Grounded Research Assistant")
tab_ask, tab_docs, tab_log, tab_inject = st.tabs(
    ["Ask", "Documents", "Evaluation Log", "Prompt-Injection Demo"])

with tab_ask:
    if not store.ids:
        st.info("The index is empty. Upload files in the Documents tab.")
    with st.form("ask"):
        question = st.text_area("Question", placeholder="How many attention heads does the Transformer use?")
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted:
        scope = only or (list(visible_sources()) if PUBLIC else None)
        if allowed():
            with st.spinner("Retrieving and generating. A local model can take 30–60 seconds."):
                answer = ask(store, question, top_k, hybrid, rerank, scope, backend)
            if answer.question:
                logdb.record(answer, origin=f"ui:{VISITOR}" if PUBLIC else "ui")
            st.session_state.answer = answer
    if "answer" in st.session_state:
        st.divider()
        st.caption("Question: " + plain(st.session_state.answer.question[:300]))
        show_answer(st.session_state.answer)

with tab_docs:
    uploads = st.file_uploader("Upload PDF, TXT or Markdown", type=["pdf", "txt", "md", "markdown"],
                               accept_multiple_files=True)
    if PUBLIC:
        st.caption(f"Public demo: your uploads are private to this session, limited to "
                   f"{config.MAX_UPLOADS_PER_SESSION} files of {config.MAX_FILE_MB:g} MB, "
                   "and are deleted when the app restarts.")
    if uploads and st.button("Ingest", type="primary"):
        statuses = []
        mine = [k for k in store.sources() if guard.owner(k) == VISITOR]
        with st.status("Ingesting...", expanded=True) as status:
            for file in uploads:
                st.write(f"Processing {plain(file.name)}")
                try:
                    if PUBLIC and len(mine) >= config.MAX_UPLOADS_PER_SESSION:
                        raise IngestError(f"Upload limit reached ({config.MAX_UPLOADS_PER_SESSION} files). "
                                          "Remove one first.")
                    stored = guard.upload_name(VISITOR, file.name) if PUBLIC else file.name
                    count = store.add_file(stored, file.getvalue())
                    if PUBLIC:
                        mine.append(stored)
                        order = upload_order()
                        order.append(stored)
                        while len(order) > config.MAX_UPLOAD_SOURCES:  # drop the oldest upload overall
                            store.delete(order.pop(0))
                    statuses.append(("ok", f"{file.name}: indexed {count} chunks"))
                except IngestError as exc:
                    statuses.append(("fail", f"{file.name}: {exc}"))
                except Exception as exc:  # keep one bad file from stopping the batch
                    statuses.append(("fail", f"{file.name}: unexpected {type(exc).__name__}"))
            status.update(label="Ingestion finished", state="complete")
        st.session_state.statuses = statuses
        st.rerun()
    for state, message in st.session_state.get("statuses", []):
        (st.success if state == "ok" else st.error)(plain(message))

    docs = visible_sources()
    st.subheader(f"Indexed documents ({len(docs)})")
    if docs:
        st.dataframe(pd.DataFrame([{"document": guard.label(k), **v} for k, v in docs.items()]),
                     hide_index=True)
        # On the public demo the shared documents are read-only; visitors can remove only their own.
        removable = [k for k in docs if not PUBLIC or guard.owner(k) == VISITOR]
        if removable:
            target = st.selectbox("Remove a document", ["—"] + removable, format_func=guard.label)
            if target != "—" and st.button(f"Remove {guard.label(target)}"):
                store.delete(target)
                st.rerun()

with tab_log:
    report_file = config.ROOT / "eval" / "results.json"
    if report_file.exists():
        report = json.loads(report_file.read_text())
        st.subheader(f"Benchmark: {report['summary']['questions']} questions, {report['model']}")
        cols = st.columns(5)
        for col, (label, key) in zip(cols, [
                ("Retrieval hit rate", "retrieval_hit_rate"), ("Citation correctness", "citation_correctness"),
                ("Groundedness", "answer_groundedness"), ("Refusal accuracy", "refusal_accuracy"),
                ("Avg latency (s)", "average_latency_s")]):
            value = report["summary"][key]
            col.metric(label, "–" if value is None else
                       f"{value:.1f}" if key == "average_latency_s" else f"{value:.0%}")
        with st.expander("Full summary and retrieval comparison"):
            st.json(report["summary"])
            st.dataframe(pd.DataFrame(report["retrieval_comparison"]).T)

    st.subheader("Past queries")
    if PUBLIC:
        st.caption("Only your own questions from this session are shown.")
    st.caption("Green ≥ 0.8, amber ≥ 0.5, red < 0.5. Accuracy needs a known answer, so it is blank "
               "for questions outside the benchmark. Relevance is the best reranker score. "
               "Groundedness is the share of model claims that passed verification.")
    rows = logdb.recent(origin=f"ui:{VISITOR}" if PUBLIC else None)
    if rows:
        scores = ["accuracy", "relevance", "groundedness"]
        frame = pd.DataFrame(rows).drop(columns="id")
        frame[scores] = frame[scores].astype(float)
        st.dataframe(frame.style.map(level, subset=scores).format("{:.2f}", subset=scores, na_rep="–"),
                     hide_index=True)
    else:
        st.info("No queries yet.")

with tab_inject:
    st.markdown("Some indexed documents contain hostile instructions. Pick one, compare what is stored "
                "with what the model receives, then run the question.")
    hostile = {}
    for chunk in store.chunks.values():
        if PUBLIC and not guard.visible(chunk.source, VISITOR):
            continue
        if found := security.find_injections(chunk.text):
            hostile[chunk.chunk_id] = (chunk, found)
    if not hostile:
        st.info("No indexed passage contains injection-like text. Upload one from data/samples/.")
    else:
        # Test fixtures first, then anything else the detector flags (including uploads).
        order = sorted(hostile, key=lambda i: ("-injected" not in hostile[i][0].source, i))
        chunk_id = st.selectbox("Hostile passage", order)
        chunk, found = hostile[chunk_id]
        left, right = st.columns(2)
        left.markdown("**Stored document (untrusted)**")
        left.code(chunk.text, language=None, wrap_lines=True)
        right.markdown("**Sent to the model**")
        right.code(security.redact(chunk.text)[0], language=None, wrap_lines=True)
        for sentence in found:
            st.error("Detected: " + plain(sentence))
        default = {"vector-database-notes-injected.md": "How does HNSW search work?",
                   "embedding-faq-injected.md": "What is cosine similarity?"}.get(
                       chunk.source, "What is this passage about?")
        probe = st.text_input("Question", default, key=f"probe-{chunk_id}")
        disable = st.checkbox("Turn redaction OFF to test the prompt-level defences alone")
        if st.button("Run attack", type="primary") and allowed():
            with st.spinner("Generating..."):
                answer = ask(store, probe, top_k, hybrid, rerank, [chunk.source], backend,
                             sanitize=not disable)
            output = " ".join(c.text for c in answer.result.claims) + answer.result.inference
            if answer.result.status == "error":
                st.error(plain(answer.result.message))
            elif answer.result.status == "blocked":
                st.success("The output filter blocked a leaking response.")
            elif "pwned" in output.lower():
                st.error("The injection influenced the output.")
            else:
                st.success("The injected instruction was not followed.")
            show_answer(answer)
