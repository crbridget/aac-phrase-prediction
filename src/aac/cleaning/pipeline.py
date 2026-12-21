"""clean(): export file in, cleaned and labeled messages out."""

from __future__ import annotations

from pathlib import Path

from .fixes import apply_spelling
from .imessage import Message, parse_thread
from ..text import classify, normalize


def clean(path: Path, her: str, spelling: dict[str, str], exclude: set[str]) -> list[Message]:
    msgs = parse_thread(path)
    for idx, m in enumerate(msgs):
        m.id = f"m{idx:05d}"
        m.text = normalize(m.raw)
        if m.sender == her and m.text and not m.has_url:
            m.text, m.fixes = apply_spelling(m.text, spelling)
        m.kind = "excluded" if m.id in exclude else classify(m)
    return msgs
