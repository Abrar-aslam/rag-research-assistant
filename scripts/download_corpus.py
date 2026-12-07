"""Download the arXiv papers and index them with the local sample documents.

Papers are fetched from arXiv at setup time and are not redistributed in this repository.
"""
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import config  # noqa: E402
from rag.ingest import IngestError  # noqa: E402
from rag.store import Store  # noqa: E402

PAPERS = {
    "attention-is-all-you-need.pdf": "1706.03762",
    "retrieval-augmented-generation.pdf": "2005.11401",
    "react-agents.pdf": "2210.03629",
    "sentence-bert.pdf": "1908.10084",
    "ragas-evaluation.pdf": "2309.15217",
    "selfcheckgpt-hallucination.pdf": "2303.08896",
    "indirect-prompt-injection.pdf": "2302.12173",
}


def download() -> None:
    config.PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    for name, arxiv_id in PAPERS.items():
        target = config.PAPERS_DIR / name
        if target.exists():
            continue
        print(f"Downloading arXiv:{arxiv_id} -> {name}")
        try:
            res = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", timeout=120)
            res.raise_for_status()
            if not res.content.startswith(b"%PDF"):
                raise requests.RequestException("response was not a PDF")
            target.write_bytes(res.content)
        except requests.RequestException as exc:
            print(f"  skipped: {exc}")
        time.sleep(3)  # arXiv asks automated clients to go slowly


def index() -> None:
    store = Store()
    indexed = store.sources()
    files = sorted(config.PAPERS_DIR.glob("*.pdf")) + sorted(config.SAMPLES_DIR.glob("*.md"))
    for path in files:
        if path.name in indexed:
            continue
        try:
            print(f"Indexed {path.name}: {store.add_file(path.name, path.read_bytes())} chunks")
        except IngestError as exc:
            print(f"Failed {path.name}: {exc}")


if __name__ == "__main__":
    download()
    index()
