"""The predictor interface every setup implements, and the first setups.

A predictor gets what she has typed so far and returns ranked suggestions:

    predict(context, partial, k) -> list[Suggestion]

    context  units of the message so far (lowercase words and numbers;
             see text.units)
    partial  letters typed of the current word, "" at a word boundary
    k        how many suggestions to return at most

A Suggestion's `units` is what picking it inserts, starting with the current
word: a word suggestion is one unit, a phrase is the rest of the phrase.

A predictor may also have begin(message), called before each message is
typed with the message's row (text, prev_text, prev_is_her, ...), so it can
use the conversation, e.g. what the other person just said. It must only
read the previous message, never the text being typed.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..text import units


@dataclass(frozen=True)
class Suggestion:
    text: str               # what the button shows
    units: tuple[str, ...]  # what picking it inserts, from the current word on


class Predictor(Protocol):
    name: str

    def predict(self, context: list[str], partial: str, k: int) -> list[Suggestion]:
        """Up to k suggestions, best first, for this point in the message."""
        ...


def word(u: str) -> Suggestion:
    """A one-word suggestion."""
    return Suggestion(u, (u,))


class PhraseBank:
    """Her phrases, best score first, that start with everything typed so far."""

    name = "phrase_bank"

    def __init__(self, rows: Iterable[dict]):
        """rows: dicts with text and score, like build_phrase_bank's output."""
        rows = sorted(rows, key=lambda r: -float(r["score"]))
        self.phrases, seen = [], set()
        for r in rows:  # skip emoji-only phrases and repeats once emoji are dropped
            u = tuple(units(r["text"]))
            if u and u not in seen:
                seen.add(u)
                self.phrases.append((r["text"], u))

    @classmethod
    def from_csv(cls, path: Path) -> PhraseBank:
        """Load a phrase bank CSV written by build_phrases.py."""
        with path.open(newline="", encoding="utf-8") as f:
            return cls(list(csv.DictReader(f)))

    def predict(self, context, partial, k):
        """Phrases whose first words match the context and whose next word starts
        with partial; picking one inserts the rest of the phrase."""
        n, ctx = len(context), tuple(context)
        out = []
        for text, u in self.phrases:
            if len(u) > n and u[:n] == ctx and u[n].startswith(partial):
                out.append(Suggestion(text, u[n:]))
                if len(out) == k:
                    break
        return out


class Unigram:
    """Her most frequent units that start with the letters typed. Ignores context.

    A sanity baseline, not a real model: anything worth keeping should beat it.
    """

    name = "unigram"

    def __init__(self, texts: Iterable[str]):
        """texts: her training messages."""
        counts = Counter(u for t in texts for u in units(t))
        self.ranked = [u for u, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]

    def predict(self, context, partial, k):
        """Her k most frequent words starting with partial."""
        out = []
        for u in self.ranked:
            if u.startswith(partial):
                out.append(word(u))
                if len(out) == k:
                    break
        return out


class Mixed:
    """Phrase slots and word slots on one grid.

    Up to `phrase_slots` buttons go to phrases and the rest to words. If one
    side has too few suggestions, the other fills its empty slots.
    """

    def __init__(self, phrases: Predictor, words: Predictor, phrase_slots: int):
        """Named like phrase_bank+ngram3_blend0.9:4 in results."""
        self.phrases, self.words, self.phrase_slots = phrases, words, phrase_slots
        self.name = f"{phrases.name}+{words.name}:{phrase_slots}"

    def begin(self, message: dict):
        """Pass the conversation on to both sides."""
        for side in (self.phrases, self.words):
            if hasattr(side, "begin"):
                side.begin(message)

    def predict(self, context, partial, k):
        """Phrases first (up to phrase_slots), then words not already shown."""
        p = self.phrases.predict(context, partial, k)
        seen = {s.units for s in p}
        w = [s for s in self.words.predict(context, partial, k) if s.units not in seen]
        take_p = p[:self.phrase_slots]
        take_w = w[:k - len(take_p)]
        return take_p + take_w + p[len(take_p):][:k - len(take_p) - len(take_w)]


class LanguageModel:
    """Next-word suggestions from a language model: its most likely words that
    start with the letters typed. Works with anything that has vocab, history()
    and distribution(), like models.ngram.KneserNey and Blend.
    """

    CACHE_SIZE = 50_000

    def __init__(self, model, name: str):
        """model: e.g. a KneserNey or Blend. name: how it shows in results."""
        self.model, self.name = model, name
        self.words = np.array(model.vocab[:-1])  # every word but the end-of-message token
        self._ranked: dict[tuple, np.ndarray] = {}
        self._masks: dict[str, np.ndarray] = {}

    def ranked(self, context: list[str]) -> np.ndarray:
        """Word indices, most likely first, for this point in the message."""
        h = self.model.history(context)
        if h not in self._ranked:
            if len(self._ranked) >= self.CACHE_SIZE:
                self._ranked.clear()
            p = self.model.distribution(h)[:-1]
            self._ranked[h] = np.argsort(-p, kind="stable")
        return self._ranked[h]

    def predict(self, context, partial, k):
        """The k most likely words starting with partial."""
        order = self.ranked(context)
        if partial:
            if partial not in self._masks:
                self._masks[partial] = np.char.startswith(self.words, partial)
            order = order[self._masks[partial][order]]
        return [word(str(w)) for w in self.words[order[:k]]]


CONTEXTS = ("none", "partner", "any")


def previous_message(message: dict, context: str) -> list[str]:
    """Units of the previous message to read first, per the context setting:

    none     nothing
    partner  the previous message, if the other person sent it (she's replying)
    any      the previous message, whoever sent it (her own last one too)
    """
    prev = message.get("prev_text")
    if context == "none" or not isinstance(prev, str):
        return []
    if context == "partner" and str(message.get("prev_is_her")).lower() in ("1", "true"):
        return []
    return units(prev)


class SubwordLM:
    """Next-word suggestions from a neural language model (models.lm.WordScorer):
    its most likely candidate words that start with the letters typed.

    context: which previous message the model reads first (see previous_message).
    """

    def __init__(self, scorer, name: str, context: str = "none"):
        """scorer: a WordScorer. name: how it shows in results."""
        if context not in CONTEXTS:
            raise ValueError(f"context must be one of {CONTEXTS}")
        self.scorer, self.name, self.context = scorer, name, context

    def begin(self, message: dict):
        """Read the previous message in the conversation, per self.context."""
        self.scorer.set_before(previous_message(message, self.context))

    def predict(self, context, partial, k):
        """The k most likely words starting with partial."""
        return [word(w) for w in self.scorer.top(context, partial, k)]
