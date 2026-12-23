"""Draw docs/architecture.png, for viewers that do not render the Mermaid diagram in the README."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "docs" / "architecture.png"
W, H = 1500, 1660
BOX_W, BOX_H = 400, 74
BLUE, GREEN, RED, GREY = "#dbe9fb", "#dcf3e0", "#fbe0e0", "#eeeeee"

image = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(image)
FONT = ImageFont.load_default(size=21)
SMALL = ImageFont.load_default(size=18)
TITLE = ImageFont.load_default(size=28)


def box(cx, y, text, fill=BLUE, width=BOX_W):
    draw.rounded_rectangle([cx - width / 2, y, cx + width / 2, y + BOX_H], 12, fill=fill, outline="#333", width=2)
    draw.multiline_text((cx, y + BOX_H / 2), text, font=FONT, fill="black", anchor="mm", align="center")


def arrow(points, label="", at=None):
    draw.line(points, fill="#333", width=2)
    (x1, y1), (x2, y2) = points[-2], points[-1]
    if x1 == x2:
        s = 1 if y2 > y1 else -1
        head = [(x2, y2), (x2 - 7, y2 - 12 * s), (x2 + 7, y2 - 12 * s)]
    else:
        s = 1 if x2 > x1 else -1
        head = [(x2, y2), (x2 - 12 * s, y2 - 7), (x2 - 12 * s, y2 + 7)]
    draw.polygon(head, fill="#333")
    if label:
        draw.text(at, label, font=SMALL, fill="#555", anchor="mm")


# Left column: ingestion
L = 240
draw.text((L, 40), "INGESTION", font=TITLE, fill="black", anchor="mm")
ingestion = ["PDF / TXT / Markdown", "Validate file\n(bad file: error, batch continues)",
             "Clean + page-aware chunking\n220 words, 40 overlap", "bge-small embeddings",
             "ChromaDB (vectors)\n+ BM25 (keywords)"]
for i, text in enumerate(ingestion):
    y = 80 + i * 120
    box(L, y, text, GREY if i == 4 else BLUE)
    if i:
        arrow([(L, y - 46), (L, y)])

# Middle column: query, with failure paths on the right
M, R = 760, 1275
draw.text((M, 40), "QUERY", font=TITLE, fill="black", anchor="mm")
steps = [
    "Question\n(too long: truncate and warn)",
    "Vector search + BM25 search",
    "Rank fusion (RRF)",
    "Cross-encoder rerank,\nde-duplicate, top-k",
    "Relevance gate",
    "Redact injected instructions,\nfence passages with random nonce",
    "Local LLM (Ollama / Groq)\nJSON schema output",
    "System prompt leak check",
    "Valid JSON?",
    "Verify each quote and number\nagainst the cited passage",
    "Answer: evidence, inference,\ncitations, conflicts flagged",
]
Y = [80 + i * 130 for i in range(len(steps))]
for i, text in enumerate(steps):
    box(M, Y[i], text, GREEN if i == len(steps) - 1 else BLUE)
    if i:
        arrow([(M, Y[i - 1] + BOX_H), (M, Y[i])])

arrow([(L + BOX_W / 2, 597), (500, 597), (500, Y[1] + 37), (M - BOX_W / 2, Y[1] + 37)])


def failure(i, text, label):
    box(R, Y[i], text, RED, 360)
    arrow([(M + BOX_W / 2, Y[i] + 37), (R - 180, Y[i] + 37)], label, ((M + R) / 2 + 12, Y[i] + 20))


failure(4, "Insufficient evidence", "off topic")
failure(6, "Error message,\napp stays up", "timeout")
failure(7, "Response blocked", "leak")
failure(8, "Error message", "fails twice")
failure(9, "Insufficient evidence", "none pass")

# Retry loop: invalid JSON goes back to the model once
arrow([(M - BOX_W / 2, Y[8] + 37), (510, Y[8] + 37), (510, Y[6] + 37), (M - BOX_W / 2, Y[6] + 37)])
draw.text((410, Y[7] + 37), "retry once", font=SMALL, fill="#555", anchor="mm")

box(M, 1530, "SQLite query log (every outcome)\nshown in the Streamlit UI", GREY)
arrow([(M, Y[-1] + BOX_H), (M, 1530)])

OUT.parent.mkdir(exist_ok=True)
image.save(OUT)
print(f"Wrote {OUT}")
