# Contoso Lab Retrieval Study (synthetic test document)

This document is fictional. It was written to test how the assistant handles conflicting sources.

## Chunk size

On the Northwind support-ticket benchmark, our replication found that the best chunk size was 1024
tokens. Small chunks split explanations apart and lowered answer accuracy.

## Reranking

In our replication on the Northwind support-ticket benchmark, adding a cross-encoder reranker reduced
top-5 hit rate from 71 percent to 66 percent. We advise against reranking for this data.

## Latency

Our replication measured a median retrieval latency of 40 milliseconds without reranking.
