"""Persistent vector store (ChromaDB) with an in-memory BM25 index over the same chunks."""
import re
import threading
from functools import lru_cache

import chromadb
from chromadb.config import Settings
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from . import config
from .ingest import Chunk, ingest

STOPWORDS = frozenset(
    "a an and are as at be by can did do does for from how in is it its of on or that the this to was "
    "were what when where which who why with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@lru_cache(maxsize=1)
def embedder() -> TextEmbedding:
    return TextEmbedding(config.EMBED_MODEL)


class Store:
    def __init__(self, path=None):
        client = chromadb.PersistentClient(
            path=str(path or config.INDEX_DIR), settings=Settings(anonymized_telemetry=False))
        self.collection = client.get_or_create_collection(
            "chunks", metadata={"hnsw:space": "cosine"}, embedding_function=None)
        self._lock = threading.Lock()
        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        got = self.collection.get(include=["documents", "metadatas"])
        self.chunks = {
            cid: Chunk(cid, meta["source"], meta["page"], doc)
            for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"])
        }
        self.ids = list(self.chunks)
        corpus = [tokenize(self.chunks[i].text) for i in self.ids]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def add_file(self, name: str, data: bytes) -> int:
        """Ingest one file, replacing any earlier version with the same name."""
        chunks = ingest(name, data)
        # Small batches keep peak memory low (the free host has about 1 GB).
        vectors = [v.tolist() for v in embedder().passage_embed(
            [c.text for c in chunks], batch_size=config.EMBED_BATCH)]
        with self._lock:
            self.collection.delete(where={"source": chunks[0].source})
            self.collection.upsert(
                ids=[c.chunk_id for c in chunks],
                documents=[c.text for c in chunks],
                embeddings=vectors,
                metadatas=[{"source": c.source, "page": c.page} for c in chunks],
            )
            self._rebuild_bm25()
        return len(chunks)

    def delete(self, source: str) -> None:
        with self._lock:
            self.collection.delete(where={"source": source})
            self._rebuild_bm25()

    def sources(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for c in self.chunks.values():
            info = out.setdefault(c.source, {"chunks": 0, "pages": 0})
            info["chunks"] += 1
            info["pages"] = max(info["pages"], c.page)
        return dict(sorted(out.items()))

    def vector_search(self, query: str, n: int, sources: list[str] | None = None) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        vector = next(iter(embedder().query_embed(query))).tolist()
        res = self.collection.query(
            query_embeddings=[vector], n_results=min(n, len(self.ids)),
            where={"source": {"$in": sources}} if sources else None, include=["distances"])
        return [(cid, 1.0 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]

    def keyword_search(self, query: str, n: int, sources: list[str] | None = None) -> list[tuple[str, float]]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.ids, scores), key=lambda p: p[1], reverse=True)
        return [(cid, float(s)) for cid, s in ranked
                if s > 0 and (not sources or self.chunks[cid].source in sources)][:n]
