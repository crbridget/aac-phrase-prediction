"""Text helpers shared by cleaning, modeling and evaluation.

Use `words()` everywhere text is split into words, so word counts,
n-gram training and keystroke-savings scoring all agree. `units()` is
`words()` plus numbers: what the app would speak, which the evaluation
harness counts taps over. Emoji aren't spoken, so they aren't units.
"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cleaning.imessage import Message

URL_RE = re.compile(r"https?://\S+")
WORD_RE = re.compile(r"[A-Za-z']+")
UNIT_RE = re.compile(r"[A-Za-z']+|[0-9]+")
QUOTE_MAP = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def normalize(text: str) -> str:
    text = text.translate(QUOTE_MAP)
    text = re.sub(r"\s+", " ", text)  # her runs of spaces and blank lines
    return text.strip()


def words(text: str) -> list[str]:
    return [w.strip("'").lower() for w in WORD_RE.findall(text) if w.strip("'")]


def units(text: str) -> list[str]:
    """What the app would speak, in order: the words from words(), plus numbers.

    Punctuation and emoji are dropped (speech strips emoji).
    """
    out = []
    for u in UNIT_RE.findall(text):
        u = u.strip("'").lower()
        if u:
            out.append(u)
    return out


def is_emoji_only(text: str) -> bool:
    return bool(text) and not any(
        unicodedata.category(c)[0] in ("L", "N") for c in text
    )


def classify(msg: Message) -> str:
    if msg.has_url:
        return "link"  # shared links carry pasted preview text, not her words
    if not msg.text:
        return "attachment" if msg.n_attachments else "system"
    if is_emoji_only(msg.text):
        return "emoji"
    return "text"

def match_key(text: str) -> str:
    """Key for deciding if two messages are the same: words only, lowercase."""
    return " ".join(words(text))