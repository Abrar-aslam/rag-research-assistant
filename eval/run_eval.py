"""Run the evaluation dataset and write eval/results.json and eval/results.csv.

    python eval/run_eval.py              # full run (uses the LLM)
    python eval/run_eval.py --retrieval  # retrieval comparison only (no LLM, fast)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rag import config, logdb, scoring  # noqa: E402
from rag.pipeline import ask  # noqa: E402
from rag.retrieve import retrieve  # noqa: E402
from rag.store import Store  # noqa: E402

CONFIGS = {
    "vector only": {"hybrid": False, "rerank": False},
    "hybrid (vector+BM25)": {"hybrid": True, "rerank": False},
    "hybrid + rerank": {"hybrid": True, "rerank": True},
}


def compare_retrieval(store: Store, top_k: int) -> dict:
    """Stricter than document hit rate: rank of the first passage containing the answer."""
    cases = [c for c in scoring.dataset() if c["type"] == "answerable"]
    report = {}
    for name, options in CONFIGS.items():
        ranks = []
        for case in cases:
            hits = retrieve(store, case["question"], top_k, **options)
            ranks.append(next((i for i, h in enumerate(hits, 1)
                               if h.chunk.source in case["sources"]
                               and any(k.lower() in h.chunk.text.lower().replace(",", "")
                                       for group in case["keywords"] for k in group)), 0))
        report[name] = {
            f"passage_hit@{top_k}": round(sum(r > 0 for r in ranks) / len(ranks), 3),
            "passage_hit@1": round(sum(r == 1 for r in ranks) / len(ranks), 3),
            "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval", action="store_true", help="retrieval comparison only")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--backend", default=config.LLM_BACKEND)
    args = parser.parse_args()

    store = Store()
    comparison = compare_retrieval(store, args.top_k)
    print(json.dumps(comparison, indent=2))
    if args.retrieval:
        (HERE / "retrieval_comparison.json").write_text(json.dumps(comparison, indent=2))
        return

    rows = []
    for case in scoring.dataset():
        answer = ask(store, case["question"], top_k=args.top_k, backend=args.backend)
        logdb.record(answer, origin="evaluation")
        row = scoring.score(case, answer)
        row["answer"] = " | ".join(f"{c.text} [{c.chunk_id}]" for c in answer.result.claims) or answer.result.message
        rows.append(row)
        print(f"{row['id']} {row['type']:<13} {row['status']:<12} acc={row['accuracy']} {row['latency_s']}s", flush=True)

    summary = scoring.summarise(rows)
    model = config.GROQ_MODEL if args.backend == "groq" else config.OLLAMA_MODEL
    (HERE / "results.json").write_text(json.dumps(
        {"model": model, "top_k": args.top_k, "summary": summary,
         "retrieval_comparison": comparison, "rows": rows}, indent=2))
    with open(HERE / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
