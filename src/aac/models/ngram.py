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

from collections import Counter, defaultdict  # dict-like tools for counting and grouping
from typing import Iterable

import numpy as np  # fast math on whole arrays at once

from ..text import units  # splits a message into lowercase words and numbers

# Fake "words" for the start and end of a message. <s> lets the model learn
# which words start messages ("i" often follows <s> <s>); </s> lets it learn
# where messages end.
BOS, EOS = "<s>", "</s>"
CACHE_SIZE = 50_000  # distributions kept per model; each is one float per vocabulary word


class KneserNey:
    def __init__(self, texts: Iterable[str], order: int = 3, vocab: Iterable[str] | None = None):
        """texts: messages to train on. vocab: words to predict over; defaults to the
        training words. Pass a shared vocab to blend models (see Blend)."""
        # --- Prepare the messages and the vocabulary ---
        # Running example in these comments: order 3, trained on "I want pizza"
        # three times and "I want juice" once.
        self.order = order  # 3: use the last 2 words to guess the next one
        sents = [units(t) for t in texts]  # "I want pizza" -> ["i", "want", "pizza"]
        sents = [s for s in sents if s]  # drop messages with no words
        # every word it can predict: the vocab passed in, or all training words
        words = sorted(set(vocab) if vocab is not None else {u for s in sents for u in s})
        self.vocab = [w for w in words if w not in (BOS, EOS)] + [EOS]  # "</s>" goes last
        # word -> its position, e.g. {"i": 0, "juice": 1, ...}, so an array of
        # probabilities can line up with the word list
        self.index = {w: i for i, w in enumerate(self.vocab)}

        # --- Count every full-length sequence (3 words for a 3-gram) ---
        top: Counter = Counter()
        pad = [BOS] * (order - 1)  # ["<s>", "<s>"]
        for s in sents:
            # ["<s>", "<s>", "i", "want", "pizza", "</s>"]; words outside the vocab become None
            toks = pad + [u if u in self.index else None for u in s] + [EOS]
            # slide a 3-word window along: (<s>,<s>,i), (<s>,i,want), (i,want,pizza), (want,pizza,</s>)
            for i in range(order - 1, len(toks)):
                gram = tuple(toks[i - order + 1:i + 1])
                if None not in gram:  # skip n-grams with words outside the vocabulary
                    top[gram] += 1
        # e.g. top[("i", "want", "pizza")] == 3, top[("i", "want", "juice")] == 1

        # --- Shorter sequences: continuation counts (the Kneser-Ney twist) ---
        # A shorter sequence isn't scored by how often it happened, but by how
        # many *different* words came before it. ("want", "pizza") only ever
        # follows "i", so it counts 1, not 3. At the single-word level, a word
        # counts how many different words it has followed: "Bridget", nearly
        # always after "Sister", scores low as a general guess.
        counts = {order: top}  # full-length sequences keep their real counts
        for n in range(order - 1, 0, -1):  # n = 2, then 1
            cont: Counter = Counter()
            for gram in counts[n + 1]:  # each *different* longer sequence...
                cont[gram[1:]] += 1  # ...adds 1 to itself minus its first word
            counts[n] = cont

        # --- Turn the counts into lookup tables, one per sequence length ---
        self.discount, self.tables = {}, {}
        for n, c in counts.items():  # for each length: 3, 2, 1
            # D for this length (docstring step 5): from how many sequences were
            # seen exactly once (n1) and exactly twice (n2); 0.5 if it can't tell
            n1 = sum(1 for v in c.values() if v == 1)
            n2 = sum(1 for v in c.values() if v == 2)
            self.discount[n] = n1 / (n1 + 2 * n2) if n1 and n2 else 0.5
            # split each sequence into "the words before" and "the next word":
            # ("i", "want", "pizza"): 3 -> under history ("i", "want"), word #pizza has count 3
            by_ctx = defaultdict(list)
            for gram, v in c.items():
                by_ctx[gram[:-1]].append((self.index[gram[-1]], v))
            # per history, store what the formula needs, as numpy arrays:
            #   idx    positions of the words that followed: [pizza, juice]
            #   cnt    their counts: [3, 1]
            #   total  sum of the counts: 4
            #   types  how many different words followed: 2
            table = {}
            for ctx, pairs in by_ctx.items():
                idx = np.array([i for i, _ in pairs])
                cnt = np.array([v for _, v in pairs], dtype=float)
                table[ctx] = (idx, cnt, cnt.sum(), len(pairs))
            self.tables[n] = table
        self._cache: dict[tuple, np.ndarray] = {}  # remembers answers so repeats are instant

    def history(self, context: list[str]) -> tuple[str, ...]:
        """The last order-1 units of a message so far, padded with <s> at the start."""
        # "Sister I want" -> ("i", "want"); at the start of a message -> ("<s>", "<s>")
        h = [BOS] * (self.order - 1) + list(context)
        return tuple(h[len(h) - (self.order - 1):]) if self.order > 1 else ()

    def distribution(self, h: tuple[str, ...]) -> np.ndarray:
        """P(w | h) over self.vocab (EOS last). Sums to 1."""
        if h in self._cache:  # already worked out: reuse it
            return self._cache[h]
        # Build the answer from the bottom up: start with every word equally
        # likely, then sharpen it with 0, then 1, then 2 words of history.
        p = np.full(len(self.vocab), 1 / len(self.vocab))
        for n in range(1, self.order + 1):
            # this history's table: () for n=1, ("want",) for n=2, ("i", "want") for n=3
            entry = self.tables[n].get(h[len(h) - (n - 1):] if n > 1 else ())
            if entry is None:
                continue  # never seen this history: keep the guess from the shorter one
            idx, cnt, total, types = entry
            d = self.discount[n]
            # docstring step 3: shrink the shorter-history guess to the held-back
            # share. For "i want": 0.75 * 2 / 4 = 0.375, the 37.5% from the docstring.
            p = p * (d * types / total)
            # docstring step 2: add the discounted counts for words seen after this
            # history. pizza gets (3 - 0.75) / 4 = 0.5625, juice (1 - 0.75) / 4 = 0.0625.
            p[idx] += (cnt - d) / total
            # the probabilities still add up to exactly 1
        if len(self._cache) >= CACHE_SIZE:  # don't let memory grow forever
            self._cache.clear()
        self._cache[h] = p
        return p  # one probability per vocabulary word, in self.vocab order

    def prob(self, word: str, context: list[str]) -> float:
        """How likely is this one word after this context? (Used in the tests.)"""
        return float(self.distribution(self.history(context))[self.index[word]])


class Blend:
    """Mix of models over a shared vocabulary: sum of weight * P_model(w | h).

    E.g. 0.9 * her model's probabilities + 0.1 * the AAC model's, word by word.
    """

    def __init__(self, models: list[KneserNey], weights: list[float]):
        # same word list in the same order, so the probability arrays line up and can be added
        assert all(m.vocab == models[0].vocab for m in models), "models need a shared vocab"
        assert abs(sum(weights) - 1) < 1e-9, "weights must sum to 1"  # e.g. 0.9 + 0.1
        # drop any model with weight 0, which saves work
        self.models = [m for m, w in zip(models, weights) if w > 0]
        self.weights = [w for w in weights if w > 0]
        self.vocab, self.index = models[0].vocab, models[0].index
        self.order = max(m.order for m in models)

    def history(self, context):
        return tuple(context)  # pass the whole context on; each model trims its own history

    def distribution(self, context: tuple[str, ...]) -> np.ndarray:
        # weighted sum of each model's probabilities, word by word
        return sum(w * m.distribution(m.history(list(context)))
                   for m, w in zip(self.models, self.weights))
