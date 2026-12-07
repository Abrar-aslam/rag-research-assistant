"""Hybrid retrieval: vector + BM25 -> reciprocal rank fusion -> rerank -> de-duplicate."""
import math
import re
from dataclasses import dataclass
from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder

from . import config
from .ingest import Chunk
from .store import Store, tokenize


@dataclass
class Hit:
    chunk: Chunk
    vector: float | None = None  # cosine similarity
    bm25: float | None = None
    rrf: float = 0.0
    rerank: float | None = None  # cross-encoder probability, 0..1


@lru_cache(maxsize=1)
def reranker() -> TextCrossEncoder:
    return TextCrossEncoder(config.RERANK_MODEL)


def _is_duplicate(a: str, b: str) -> bool:
    # Texts that differ in a number are not duplicates: that is how contradictions look.
    if set(re.findall(r"\d+(?:\.\d+)?", a)) != set(re.findall(r"\d+(?:\.\d+)?", b)):
        return False
    x, y = set(tokenize(a)), set(tokenize(b))
    return bool(x | y) and len(x & y) / len(x | y) >= config.DUPLICATE_JACCARD


def retrieve(store: Store, query: str, top_k: int = config.TOP_K, hybrid: bool = True,
             rerank: bool = True, sources: list[str] | None = None) -> list[Hit]:
    hits: dict[str, Hit] = {}

    def fuse(results, field):
        for rank, (cid, score) in enumerate(results, start=1):
            hit = hits.setdefault(cid, Hit(store.chunks[cid]))
            setattr(hit, field, score)
            hit.rrf += 1.0 / (config.RRF_K + rank)

    fuse(store.vector_search(query, config.CANDIDATES, sources), "vector")
    if hybrid:
        fuse(store.keyword_search(query, config.CANDIDATES, sources), "bm25")

    ranked = sorted(hits.values(), key=lambda h: h.rrf, reverse=True)
    if rerank and ranked:
        logits = reranker().rerank(query, [h.chunk.text for h in ranked])
        for hit, logit in zip(ranked, logits):
            hit.rerank = 1.0 / (1.0 + math.exp(-logit))
        ranked.sort(key=lambda h: h.rerank, reverse=True)

    unique: list[Hit] = []
    for hit in ranked:
        if not any(_is_duplicate(hit.chunk.text, kept.chunk.text) for kept in unique):
            unique.append(hit)
        if len(unique) == top_k:
            break
    return unique
