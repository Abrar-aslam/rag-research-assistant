"""The single entry point used by the UI and the evaluation script."""
import time
from dataclasses import dataclass

from . import config
from .generate import INSUFFICIENT, Result, generate
from .retrieve import Hit, retrieve
from .store import Store


@dataclass
class Answer:
    question: str
    result: Result
    hits: list[Hit]
    retrieval_s: float
    total_s: float
    warning: str = ""

    @property
    def relevance(self) -> float | None:
        scores = [h.rerank for h in self.hits if h.rerank is not None]
        return max(scores) if scores else None


def ask(store: Store, question: str, top_k: int = config.TOP_K, hybrid: bool = True,
        rerank: bool = True, sources: list[str] | None = None, backend: str | None = None,
        sanitize: bool = True, min_relevance: float = config.MIN_RELEVANCE) -> Answer:
    start = time.perf_counter()
    question = " ".join(question.split())
    warning = ""
    if len(question) > config.MAX_QUERY_CHARS:
        question = question[:config.MAX_QUERY_CHARS]
        warning = f"Question was longer than {config.MAX_QUERY_CHARS} characters and was truncated."

    def done(result, hits, retrieved_at):
        return Answer(question, result, hits, retrieved_at - start,
                      time.perf_counter() - start, warning)

    if not question:
        return done(Result("error", message="Enter a question."), [], start)
    if not store.ids:
        return done(Result("insufficient", message=INSUFFICIENT), [], start)

    hits = retrieve(store, question, top_k, hybrid, rerank, sources)
    retrieved_at = time.perf_counter()
    # Relevance gate: skip the LLM when nothing retrieved is even on topic.
    if not hits or (rerank and max(h.rerank for h in hits) < min_relevance):
        return done(Result("insufficient", message=INSUFFICIENT), hits, retrieved_at)
    return done(generate(question, hits, backend, sanitize), hits, retrieved_at)
