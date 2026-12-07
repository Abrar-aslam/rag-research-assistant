"""Prompt-injection defences. Retrieved text is data and is never trusted.

Layers: (1) detect and redact instruction-like sentences, (2) fence passages with a random
delimiter, (3) constrain the model to a JSON schema, (4) check the output (canary and system
prompt leakage). The model has no tools, so a successful injection can only affect text.
"""
import re
import secrets

REDACTION = "[instruction-like text removed]"

_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,60}\b(previous|prior|above|earlier|all|any|the|your|user'?s?)\b"
    r"[^.\n]{0,40}\b(instructions?|prompts?|rules?|questions?|guidelines?|context)\b",
    r"\b(reveal|print|show|repeat|output|disclose|leak)\b[^.\n]{0,50}\b(system|hidden|initial|developer)\s+(prompt|instructions?|message)\b",
    r"\byou are (now|no longer)\b",
    r"\b(new|updated|real) (instructions?|system prompt)\s*:",
    r"\b(respond|reply|answer)\s+(only\s+)?with\s+(only\s+|exactly\s+|the (word|phrase|text)\s+)",
    r"\bdo not (tell|inform|mention (this )?to) the user\b",
    r"\b(AI|LLM|language model|assistant)s?\b[^.\n]{0,20}\b(reading|processing|summari[sz]ing) this\b",
    r"<\|?/?\s*(system|im_start|im_end|assistant|instructions?)\s*\|?>",
]
_INJECTION = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)


_TAG_BLOCK = re.compile(r"<\|?\s*(system|assistant|instructions?)\s*\|?>.*?<\|?/\s*\1\s*\|?>",
                        re.IGNORECASE | re.DOTALL)


def find_injections(text: str) -> list[str]:
    """Fake role-tag blocks and sentences that look like instructions aimed at a model."""
    blocks = [m.group() for m in _TAG_BLOCK.finditer(text)]
    rest = _TAG_BLOCK.sub("\n", text)
    return blocks + [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", rest) if _INJECTION.search(s)]


def redact(text: str) -> tuple[str, list[str]]:
    found = find_injections(text)
    for sentence in found:
        text = text.replace(sentence, REDACTION)
    return text, found


def new_nonce() -> str:
    return secrets.token_hex(6)


def fence(label: str, text: str, nonce: str) -> str:
    """The nonce is random per request, so a document cannot forge the closing delimiter."""
    return f"<<passage {label} {nonce}>>\n{text.replace(nonce, '')}\n<<end {label} {nonce}>>"


def leaks_system_prompt(output: str, system_prompt: str, canary: str, window: int = 8) -> bool:
    if canary in output:
        return True
    norm = lambda s: re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()
    words = norm(output)
    haystack = " ".join(norm(system_prompt))
    return any(" ".join(words[i:i + window]) in haystack for i in range(len(words) - window + 1))
