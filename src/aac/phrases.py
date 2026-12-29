"""Build her phrase bank: her distinct messages, ranked by count and recency.

Used by scripts/build_phrases.py (writes the CSV) and scripts/evaluate.py
and scripts/tune_phrases.py (build banks with different settings in memory).
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher

import pandas as pd

from .text import match_key, words

# tuned on val; a use this many days before the latest message counts half; None = no fading
HALF_LIFE_DAYS = 180
WORD_RATIO = 0.75     # difflib similarity between the one differing word
MIN_COUNT = 1         # tuned on val; drop phrases used fewer times than this


def is_variant(a, b, word_ratio=WORD_RATIO):
    """Same words except one, and that one is a close spelling."""
    wa, wb = a.split(), b.split()
    if len(wa) != len(wb):
        return False
    diffs = [(x, y) for x, y in zip(wa, wb, strict=True) if x != y]
    return len(diffs) == 1 and SequenceMatcher(None, *diffs[0]).ratio() >= word_ratio


def merge_near_duplicates(counts, word_ratio=WORD_RATIO):
    """Map each key to a more common key it's a spelling variant of, or to itself."""
    canon, kept = {}, []
    for key in sorted(counts, key=lambda k: (-counts[k], k)):  # most common first
        match = next((k for k in kept if is_variant(key, k, word_ratio)), None)
        canon[key] = match or key
        if match is None:
            kept.append(key)
    return canon


def build_phrase_bank(msgs: pd.DataFrame, half_life_days: float | None = HALF_LIFE_DAYS,
                      min_count: int = MIN_COUNT, word_ratio: float = WORD_RATIO):
    """msgs: her messages with timestamp and text columns.

    Returns (phrases sorted best first, {merged key: key it merged into}).
    """
    msgs = msgs[["timestamp", "text"]].copy()
    msgs["timestamp"] = pd.to_datetime(msgs["timestamp"])
    msgs["key"] = msgs["text"].fillna("").map(match_key)
    msgs = msgs[msgs["key"] != ""]

    # merge spelling variants into the more common key
    canon = merge_near_duplicates(Counter(msgs["key"]), word_ratio)
    merges = {k: v for k, v in canon.items() if k != v}
    msgs["key"] = msgs["key"].map(canon)

    # recency weight: relative to the latest input message, so train never sees later dates
    if half_life_days:
        age_days = (msgs["timestamp"].max() - msgs["timestamp"]).dt.days
        msgs["weight"] = 0.5 ** (age_days / half_life_days)
    else:
        msgs["weight"] = 1.0

    rows = []
    for key, g in msgs.groupby("key"):
        spellings = g.groupby("text")["timestamp"].agg(["count", "max"])
        # the most used spelling, then the most recent
        text = spellings.sort_values(["count", "max"], ascending=False).index[0]
        rows.append({
            "key": key,
            "text": text,
            "count": len(g),
            "score": round(g["weight"].sum(), 3),
            "first_used": g["timestamp"].min().date().isoformat(),
            "last_used": g["timestamp"].max().date().isoformat(),
            "n_words": len(words(text)),
            "n_spellings": len(spellings),
        })

    phrases = pd.DataFrame(rows)
    phrases = phrases[phrases["count"] >= min_count]
    phrases = phrases.sort_values(["score", "count"], ascending=False).reset_index(drop=True)
    return phrases, merges
