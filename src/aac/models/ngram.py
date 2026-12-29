"""N-gram language model: guesses the next word from the last few words.

The goal: she has typed "I want". Give every word a probability of coming
next, so the most likely ones go on the buttons. A 3-gram looks at the last
2 words (the "history", h); anything earlier is ignored.

How it works, with "I want" followed by "pizza" 3 times and "juice" once:

1. Count what came next: pizza 3/4, juice 1/4.
2. Counting alone gives every other word 0%, but she may still type
   "I want to go" someday. So each count is shaved by a small discount D
   (about 0.75): pizza 2.25, juice 0.25. That frees up 1.5 of 4, or 37.5%.
3. The freed 37.5% is shared out using a shorter history: what follows
   just "want"? If that's unknown too, what's common overall? At the very
   bottom, every word gets an equal tiny share, so no word is impossible.
   The more different words followed "I want", the more is freed up.
4. The "Kneser-Ney" part: in those shorter-history guesses, a word scores
   by how many different words it has followed, not by how often it
   appears. "Bridget" is frequent but nearly always comes after "Sister",
   so it's a poor guess in a new context like "I miss"; "you" follows many
   different words, so it's a good one.
5. D isn't hand-picked: it's set from how many word pairs appeared exactly
   once versus exactly twice. More one-offs mean more probability is held
   back for words not seen yet.

As a formula, for history h and word w:

    P(w | h) = max(c(h, w) - D, 0) / c(h)  +  D * T(h) / c(h) * P(w | h')

    c(h, w)  times w followed h (step 1); at shorter histories, how many
             different words came before (step 4)
    c(h)     total of c(h, w) over all words
    T(h)     how many different words followed h
    h'       h without its first word (step 3)
    D        n1 / (n1 + 2 * n2), from the number of pairs seen once (n1)
             and twice (n2) at that history length (step 5; Ney et al., 1994)

This is interpolated Kneser-Ney, the standard smoothing for n-grams.
`distribution(h)` computes P(w | h) for every vocabulary word at once (a
numpy array), so prediction can sort them and keep those that start with
the letters she has typed. Words are split with text.units.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable

import numpy as np

from ..text import units

BOS, EOS = "<s>", "</s>"  # start and end of a message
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
        self.index = {w: i for i, w in enumerate(self.vocab)}  # word -> position in arrays

        # 1. Count every full-length sequence, e.g. ("i", "want", "pizza") for a 3-gram
        top: Counter = Counter()
        pad = [BOS] * (order - 1)
        for s in sents:
            toks = pad + [u if u in self.index else None for u in s] + [EOS]
            for i in range(order - 1, len(toks)):
                gram = tuple(toks[i - order + 1:i + 1])
                if None not in gram:  # skip n-grams with words outside the vocabulary
                    top[gram] += 1

        # 2. Shorter sequences use continuation counts: how many different words
        #    came before, not how often they happened (docstring step 4)
        counts = {order: top}
        for n in range(order - 1, 0, -1):
            cont: Counter = Counter()
            for gram in counts[n + 1]:
                cont[gram[1:]] += 1
            counts[n] = cont

        # 3. Per sequence length: the discount D, and for each history the words
        #    that followed it as arrays: (positions, counts, total, how many different)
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
        # Start with every word equally likely, then sharpen with 1, 2, ... words of history
        p = np.full(len(self.vocab), 1 / len(self.vocab))
        for n in range(1, self.order + 1):
            entry = self.tables[n].get(h[len(h) - (n - 1):] if n > 1 else ())
            if entry is None:
                continue  # unseen history: keep the shorter history's guess
            idx, cnt, total, types = entry
            d = self.discount[n]
            p = p * (d * types / total)  # shrink the shorter guess to the held-back share
            p[idx] += (cnt - d) / total  # add the discounted counts for words seen here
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
        self.models = [m for m, w in zip(models, weights, strict=True) if w > 0]
        self.weights = [w for w in weights if w > 0]
        self.vocab, self.index = models[0].vocab, models[0].index
        self.order = max(m.order for m in models)

    def history(self, context):
        return tuple(context)  # each model cuts its own history

    def distribution(self, context: tuple[str, ...]) -> np.ndarray:
        return sum(w * m.distribution(m.history(list(context)))
                   for m, w in zip(self.models, self.weights, strict=True))
