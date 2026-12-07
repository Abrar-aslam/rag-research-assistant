# Northwind Lab Retrieval Study (synthetic test document)

This document is fictional. It was written to test how the assistant handles conflicting sources.

## Chunk size

On the Northwind support-ticket benchmark, the best chunk size was 256 tokens. Larger chunks diluted
the relevant sentence and lowered answer accuracy.

## Reranking

Adding a cross-encoder reranker on the Northwind support-ticket benchmark improved top-5 hit rate from
71 percent to 84 percent. The team recommends enabling reranking in production.

## Keyword search

On the Northwind support-ticket benchmark, hybrid search that combines BM25 with vector search beat
vector search alone, especially for queries containing error codes.
