"""Whole-word next-word probabilities from a subword language model.

Models like SmolLM2 and Qwen2.5 predict word pieces (tokens), not words: "pizza"
may be one token, "cramps" two (" cr" + "amps"). To rank candidate words, each
word is scored over all of its pieces:

    log P(word | context) = sum of log P(piece_i | context, pieces before i)

1. One pass over the context gives the probability of every possible first piece,
   which is the whole score for one-piece words.
2. Words with more pieces are scored in batches that reuse the context pass
   (its key-value cache), grouped by how many pieces they have.

`scores()` does that for every word. `top()` gives the same top k but skips most
of step 2: a word can't be more likely than its first piece, so a multi-piece
word only needs its full score if its first piece beats the current k-th best
word. That's usually a few words, not hundreds. The context pass is cached,
so typing letters of the same word only filters and occasionally scores a few
more words.

Approximation: a word's score doesn't check that the word ends there ("piz" +
"za" also starts "pizzas"); fine for ranking a fixed list of whole words.
"""

from __future__ import annotations

import copy
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BATCH = 256  # multi-piece words scored per forward pass; bounds memory (batch x pieces x vocab)


def best_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


class WordScorer:
    def __init__(self, model_name: str, words: list[str], device: str | None = None,
                 dtype: torch.dtype = torch.float32):
        self.device = device or best_device()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.words = list(words)
        start = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self.start_id = start
        # pieces for each word mid-message (" pizza") and at the start of a message ("pizza")
        self.pieces = {
            "mid": [self.tok(" " + w, add_special_tokens=False).input_ids for w in self.words],
            "start": [self.tok(w, add_special_tokens=False).input_ids for w in self.words],
        }
        self.groups = {where: self._group(p) for where, p in self.pieces.items()}
        self.word_array = np.array(self.words)
        self._masks: dict[str, np.ndarray] = {}
        self._state = None  # (context, where, cache, bound, exact, known) for the last context

    def _group(self, pieces):
        """Per piece count: word indices and their pieces as a tensor."""
        first = torch.tensor([p[0] for p in pieces], device=self.device)
        by_len = defaultdict(list)
        for i, p in enumerate(pieces):
            if len(p) > 1:
                by_len[len(p)].append(i)
        multi = {n: (torch.tensor(idx, device=self.device),
                     torch.tensor([pieces[i] for i in idx], device=self.device))
                 for n, idx in by_len.items()}
        return first, multi

    def n_multi_piece(self, where: str = "mid") -> int:
        return sum(len(idx) for idx, _ in self.groups[where][1].values())

    def _context_pass(self, context: list[str]):
        where = "mid" if context else "start"
        ids = [self.start_id] + (self.tok(" ".join(context), add_special_tokens=False).input_ids
                                 if context else [])
        return where, self.model(torch.tensor([ids], device=self.device), use_cache=True)

    def _score_rest(self, cache, pieces: torch.Tensor) -> torch.Tensor:
        """Sum of log P(piece_i | context, earlier pieces) for pieces 2..n, per row."""
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(len(pieces))
        o = self.model(pieces[:, :-1], past_key_values=c, use_cache=False)
        logp = torch.log_softmax(o.logits.float(), -1)
        return logp.gather(-1, pieces[:, 1:].unsqueeze(-1)).squeeze(-1).sum(-1)

    @torch.no_grad()
    def top(self, context: list[str], partial: str, k: int) -> list[str]:
        """The k most likely words that start with `partial`, best first."""
        if self._state is None or self._state[0] != tuple(context):
            where, out = self._context_pass(context)
            first, _ = self.groups[where]
            bound = torch.log_softmax(out.logits[0, -1].float(), -1)[first].cpu().numpy()
            known = np.array([len(p) == 1 for p in self.pieces[where]])
            self._state = (tuple(context), where, out.past_key_values, bound, bound.copy(), known)
        _, where, cache, bound, exact, known = self._state

        if partial not in self._masks:
            self._masks[partial] = np.char.startswith(self.word_array, partial)
        cand = np.nonzero(self._masks[partial])[0]
        # Any unscored word whose first-piece bound beats the k-th best known score
        # could make the top k: score all of them in one pass per piece count.
        known_vals = np.sort(exact[cand[known[cand]]])[::-1]
        kth = known_vals[k - 1] if len(known_vals) >= k else -np.inf
        need = cand[~known[cand] & (bound[cand] > kth)]
        by_len = defaultdict(list)
        for i in need:
            by_len[len(self.pieces[where][i])].append(i)
        for idx in by_len.values():
            for s in range(0, len(idx), BATCH):
                b = idx[s:s + BATCH]
                pieces = torch.tensor([self.pieces[where][i] for i in b], device=self.device)
                exact[b] = bound[b] + self._score_rest(cache, pieces).cpu().numpy()
                known[b] = True
        # unscored words left have bound <= kth, so they can't beat the top k
        val = np.where(known[cand], exact[cand], -np.inf)
        return [self.words[i] for i in cand[np.argsort(-val, kind="stable")[:k]]]

    @torch.no_grad()
    def scores(self, context: list[str], first_piece_only: bool = False) -> torch.Tensor:
        """log P(word | context) for every word, in self.words order."""
        where, out = self._context_pass(context)
        first, multi = self.groups[where]
        scores = torch.log_softmax(out.logits[0, -1].float(), -1)[first]
        if first_piece_only:
            return scores.cpu()

        for idx, pieces in multi.values():
            for s in range(0, len(idx), BATCH):
                scores[idx[s:s + BATCH]] += self._score_rest(out.past_key_values, pieces[s:s + BATCH])
        return scores.cpu()
