"""Turn an imessage-exporter thread into clean, one-per-row messages.

    imessage.py   reading the export format
    text.py       normalizing, tokenizing and classifying text
    fixes.py      hand-maintained spelling map, exclude list, dictionary check
    pipeline.py   clean(): runs the steps in order
    outputs.py    messages.csv, her_phrases.csv, review.md
"""

from .imessage import Message
from .pipeline import clean
from ..text import normalize, words

__all__ = ["Message", "clean", "normalize", "words"]
