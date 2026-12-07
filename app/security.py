"""Input hygiene and privacy helpers.

These are *defence in depth*, not a guarantee: prompt injection cannot be fully solved by
filtering, so we also constrain the model and validate its output.
"""

from __future__ import annotations

import re

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Anything that looks like our own prompt delimiters is removed so text can't "close" a block.
_DELIMITERS = re.compile(r"</?\s*(sources?|question)\b[^>]*>", re.IGNORECASE)

_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("NI_NUMBER", re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b", re.I)),
    ("PHONE", re.compile(r"(?<!\d)(?:\+44\s?|0)(?:\d\s?){9,10}(?!\d)")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
]


def clean_text(text: str) -> str:
    """Remove control characters and our prompt delimiters; collapse whitespace."""
    text = _CONTROL.sub("", text)
    text = _DELIMITERS.sub("", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def redact_pii(text: str) -> tuple[str, int]:
    """Replace obvious personal identifiers with placeholders. Returns (text, redaction count).

    Data minimisation: the model and the logs never need someone's email or phone number to
    answer a question about guidance.
    """
    total = 0
    for label, pattern in _PII_PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        total += n
    return text, total
