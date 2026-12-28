"""kNN-LM: next-word suggestions from similar moments in her past messages.

The language model turns "the message so far" into a vector (its last hidden
state): messages heading the same way get nearby vectors. The datastore holds
one vector for every word in her messages, paired with the word that came
next:

    "i need a" -> hug       "can you" -> come       "i want" -> pizza

While she types, the current vector is compared with all of them. The 16
closest vote for the word that followed them, closer ones counting more:

    p_knn(word) = share of the neighbors' vote that went to that word

and that is mixed with the language model:

    p(word) = lam * p_knn(word) + (1 - lam) * p_lm(word)

So the model keeps its general phrasing, and her own word choices (names,
topics) get a boost exactly when she is in a similar spot to before. Nothing
is retrained; adding messages to the datastore is instant.

Reference: Khandelwal et al., "Generalization through Memorization: Nearest
Neighbor Language Models" (ICLR 2020).
"""

from __future__ import annotations

import numpy as np
import torch

from ..text import units

NEIGHBORS = 16


class Datastore:
    """Vectors for every point in her messages, and the word that came next.

    scorer  the WordScorer whose model makes the vectors and whose word list
            the votes are over (words outside it are left out)
    texts   her messages
    """

    def __init__(self, scorer, texts, neighbors: int = NEIGHBORS):
        self.scorer, self.neighbors = scorer, neighbors
        index = {w: i for i, w in enumerate(scorer.words)}
        keys, values = [], []
        for text in texts:
            u = units(text)
            full = scorer.context_ids(u)
            hidden = None
            for i, w in enumerate(u):
                if w not in index:
                    continue
                ids = scorer.context_ids(u[:i])
                if full[:len(ids)] == ids:  # usual case: one pass over the message covers it
                    hidden = scorer.hidden_states(u) if hidden is None else hidden
                    keys.append(hidden[len(ids) - 1])
                else:  # the pieces split differently mid-message: run the prefix alone
                    keys.append(scorer.hidden_states(u[:i])[-1])
                values.append(index[w])
        self.keys = torch.stack(keys) if keys else torch.empty(0)
        self.values = np.array(values)

    def __len__(self) -> int:
        return len(self.values)

    def probs(self, query: torch.Tensor) -> np.ndarray:
        """p_knn over the scorer's words for one vector (most entries are 0).

        Neighbors are weighted by exp(-distance / mean distance), so the
        weighting doesn't depend on the scale of the vectors.
        """
        out = np.zeros(len(self.scorer.words))
        if not len(self):
            return out
        d = ((self.keys - query) ** 2).sum(-1)
        n = min(self.neighbors, len(self))
        dist, idx = torch.topk(d, n, largest=False)
        dist = dist.float().cpu().numpy()
        w = np.exp(-dist / max(dist.mean(), 1e-9))
        np.add.at(out, self.values[idx.cpu().numpy()], w / w.sum())
        return out
