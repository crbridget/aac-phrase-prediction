"""clean(): export file in, cleaned and labeled messages out."""

from __future__ import annotations

from pathlib import Path

from .fixes import apply_spelling
from .imessage import Message, parse_thread
from ..text import classify, normalize


def clean(path: Path, her: str, spelling: dict[str, str], exclude: set[str]) -> list[Message]:
    # parse out the messages
    msgs = parse_thread(path)
    for idx, m in enumerate(msgs):
        # assign an ID
        m.id = f"m{idx:05d}"
        # normalize text
        m.text = normalize(m.raw)
        if m.sender == her and m.text and not m.has_url:
            # fix spelling
            m.text, m.fixes = apply_spelling(m.text, spelling)
        # classify type of message
        m.kind = "excluded" if m.id in exclude else classify(m)
    return msgs