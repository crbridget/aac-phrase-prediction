"""Interpolated Kneser-Ney n-gram language model over text.units.

    P(w | h) = max(c(h, w) - D, 0) / c(h)  +  D * T(h) / c(h) * P(w | h')

c is the raw count at the highest order and the continuation count (how
many different words came before) at lower orders; T(h) is how many
different words followed h; h' is h without its first word. The lowest
order backs off to a uniform distribution over the vocabulary, so every
word in the vocabulary gets some probability. D is estimated per order as
n1 / (n1 + 2 * n2) from the counts-of-counts (Ney et al., 1994).

`distribution(h)` returns P(w | h) for the whole vocabulary at once as a
numpy array, which is what word prediction needs: rank every word, then
keep the ones that start with the letters typed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable

import numpy as np

from ..text import units

BOS, EOS = "<s>", "</s>"
CACHE_SIZE = 50_000  # distributions kept per model; each is one float per vocabulary word


class KneserNey:
    def __init__(self, texts: Iterable[str], order: int = 3, vocab: Iterable[str] | None = None):
        """texts: messages to train on. vocab: words to predict over; defaults to the
        training words. Pass a shared vocab to blend models (see Blend)."""
        self.order = order
        sents = [units(t) for t in texts]
        sents = [s for s in sents if s]
        words = sorted(set(vocab) if vocab is not None else {u for s in sents for u in s})
        self.vocab = [w for w in words if w not in (BOS, EOS)] + [EOS]
        self.index = {w: i for i, w in enumerate(self.vocab)}

        # highest-order counts
        top: Counter = Counter()
        pad = [BOS] * (order - 1)
        for s in sents:
            toks = pad + [u if u in self.index else None for u in s] + [EOS]
            for i in range(order - 1, len(toks)):
                gram = tuple(toks[i - order + 1:i + 1])
                if None not in gram:  # skip n-grams with words outside the vocabulary
                    top[gram] += 1

        # lower orders: continuation counts, from the distinct n-grams one order up
        counts = {order: top}
        for n in range(order - 1, 0, -1):
            cont: Counter = Counter()
            for gram in counts[n + 1]:
                cont[gram[1:]] += 1
            counts[n] = cont

        # per order: discount, and per context the next words as arrays
        self.discount, self.tables = {}, {}
        for n, c in counts.items():
            n1 = sum(1 for v in c.values() if v == 1)
            n2 = sum(1 for v in c.values() if v == 2)
            self.discount[n] = n1 / (n1 + 2 * n2) if n1 and n2 else 0.5
            by_ctx = defaultdict(list)
            for gram, v in c.items():
                by_ctx[gram[:-1]].append((self.index[gram[-1]], v))
            table = {}
            for ctx, pairs in by_ctx.items():
                idx = np.array([i for i, _ in pairs])
                cnt = np.array([v for _, v in pairs], dtype=float)
                table[ctx] = (idx, cnt, cnt.sum(), len(pairs))
            self.tables[n] = table
        self._cache: dict[tuple, np.ndarray] = {}

    def history(self, context: list[str]) -> tuple[str, ...]:
        """The last order-1 units of a message so far, padded with <s> at the start."""
        h = [BOS] * (self.order - 1) + list(context)
        return tuple(h[len(h) - (self.order - 1):]) if self.order > 1 else ()

    def distribution(self, h: tuple[str, ...]) -> np.ndarray:
        """P(w | h) over self.vocab (EOS last). Sums to 1."""
        if h in self._cache:
            return self._cache[h]
        p = np.full(len(self.vocab), 1 / len(self.vocab))
        for n in range(1, self.order + 1):
            entry = self.tables[n].get(h[len(h) - (n - 1):] if n > 1 else ())
            if entry is None:
                continue  # unseen context: keep the lower-order estimate
            idx, cnt, total, types = entry
            d = self.discount[n]
            p = p * (d * types / total)
            p[idx] += (cnt - d) / total
        if len(self._cache) >= CACHE_SIZE:
            self._cache.clear()
        self._cache[h] = p
        return p

    def prob(self, word: str, context: list[str]) -> float:
        return float(self.distribution(self.history(context))[self.index[word]])


class Blend:
    """Mix of models over a shared vocabulary: sum of weight * P_model(w | h)."""

    def __init__(self, models: list[KneserNey], weights: list[float]):
        assert all(m.vocab == models[0].vocab for m in models), "models need a shared vocab"
        assert abs(sum(weights) - 1) < 1e-9, "weights must sum to 1"
        self.models = [m for m, w in zip(models, weights) if w > 0]
        self.weights = [w for w in weights if w > 0]
        self.vocab, self.index = models[0].vocab, models[0].index
        self.order = max(m.order for m in models)

    def history(self, context):
        return tuple(context)  # each model cuts its own history

    def distribution(self, context: tuple[str, ...]) -> np.ndarray:
        return sum(w * m.distribution(m.history(list(context)))
                   for m, w in zip(self.models, self.weights))
