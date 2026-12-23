"""Load PDF/TXT/Markdown, clean the text and split it into page-aware chunks."""
import io
import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from . import config

logging.getLogger("pypdf").setLevel(logging.ERROR)

SUPPORTED = {".pdf", ".txt", ".md", ".markdown"}


class IngestError(Exception):
    """A file that cannot be ingested; the message is safe to show to the user."""


@dataclass
class Chunk:
    chunk_id: str  # e.g. "react-p3-c2"
    source: str    # file name
    page: int      # 1-based; text files are a single page
    text: str


def load_pages(name: str, data: bytes) -> list[str]:
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise IngestError(f"Unsupported file type '{suffix}'. Use PDF, TXT or Markdown.")
    if not data.strip():
        raise IngestError("File is empty.")
    if len(data) > config.MAX_FILE_MB * 1024 * 1024:
        raise IngestError(f"File is larger than {config.MAX_FILE_MB:g} MB.")

    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            page_count = len(reader.pages)
        except Exception as exc:  # pypdf raises many unrelated types on corrupt input
            raise IngestError(f"Corrupt or unreadable PDF ({type(exc).__name__}).") from exc
        if page_count > config.MAX_PAGES:
            raise IngestError(f"PDF has {page_count} pages. The limit is {config.MAX_PAGES}.")
        try:
            pages = [page.extract_text() or "" for page in reader.pages]
        except Exception as exc:
            raise IngestError(f"Corrupt or unreadable PDF ({type(exc).__name__}).") from exc
    else:
        if b"\x00" in data:
            raise IngestError("File looks binary, not text.")
        pages = [data.decode("utf-8", errors="replace")]

    if not any(p.strip() for p in pages):
        raise IngestError("No extractable text (empty or scanned image PDF).")
    return pages


def _strip_running_headers(pages: list[str]) -> list[str]:
    """Drop first/last lines that repeat on most pages (headers, footers)."""
    if len(pages) < 4:
        return pages
    edges = Counter()
    for page in pages:
        lines = [ln.strip() for ln in page.splitlines() if ln.strip()]
        edges.update(set(lines[:1] + lines[-1:]))
    repeated = {ln for ln, n in edges.items() if n > len(pages) / 2}
    return ["\n".join(ln for ln in p.splitlines() if ln.strip() not in repeated) for p in pages]


def clean(text: str) -> str:
    text = text.replace("\x00", " ").encode("utf-8", "ignore").decode("utf-8")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # re-join hyphenated words
    text = re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.M)  # bare page numbers
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _is_bibliography(text: str) -> bool:
    """Reference lists match many queries lexically but answer none of them."""
    words = len(text.split()) or 1
    markers = len(re.findall(r"\b(?:19|20)\d{2}[a-z]?\.|arXiv|In Proceedings|pages \d+", text))
    return markers / words > 0.035


def _units(text: str, max_words: int) -> list[str]:
    """Sentences; any sentence longer than max_words is hard-split."""
    units = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n\n+", text):
        words = sentence.split()
        for i in range(0, len(words), max_words):
            units.append(" ".join(words[i:i + max_words]))
    return units


def split(text: str, size: int = config.CHUNK_WORDS,
          overlap: int = config.CHUNK_OVERLAP_WORDS) -> list[str]:
    """Pack whole sentences up to `size` words, carrying ~`overlap` words forward."""
    chunks: list[str] = []
    window: list[str] = []
    count = 0
    for unit in _units(text, size):
        n = len(unit.split())
        if window and count + n > size:
            chunks.append(" ".join(window))
            tail: list[str] = []
            kept = 0
            for prev in reversed(window):
                length = len(prev.split())
                if kept + length > overlap or kept + length + n > size:
                    break
                tail.insert(0, prev)
                kept += length
            window, count = tail, kept
        window.append(unit)
        count += n
    if window:
        chunks.append(" ".join(window))
    return chunks


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-")[:40] or "doc"


def ingest(name: str, data: bytes) -> list[Chunk]:
    """Chunks never cross a page boundary, so every citation has an exact page."""
    name = Path(name).name  # discard any path supplied by the uploader
    pages = _strip_running_headers(load_pages(name, data))
    slug = _slug(name)
    chunks = []
    for page_no, raw in enumerate(pages, start=1):
        pieces = [p for p in split(clean(raw)) if len(p.split()) >= 8 and not _is_bibliography(p)]
        for i, piece in enumerate(pieces, start=1):
            chunks.append(Chunk(f"{slug}-p{page_no}-c{i}", name, page_no, piece))
    if not chunks:
        raise IngestError("No usable text left after cleaning (file too short).")
    return chunks
