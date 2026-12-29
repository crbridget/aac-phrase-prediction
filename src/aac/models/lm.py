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

With use_knn(), a kNN datastore of her messages (models.knn) is mixed in:
only the few words its neighbors vote for need exact scores, so top() stays
fast.

A LoRA adapter from scripts/finetune_lm.py can be passed as `adapter`; it is
merged into the model's weights, so a fine-tuned model is exactly as fast.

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
    """The Mac's GPU (mps) if there is one, else the CPU."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def start_id(tok) -> int:
    """The token every message starts after."""
    return tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id


def context_ids(tok, context: list[str], before: list[str] | None = None) -> list[int]:
    """Token ids for a message so far, as the scorer sees it: the start token,
    then the units joined by spaces. Fine-tuning uses the same format.

    before: the previous message in the conversation (e.g. what the other
    person just said), put first as a message of its own: start token,
    its units, start token again. Models like SmolLM2 use one token to
    start and end messages, so this reads as one message after another.
    """
    start = start_id(tok)
    ids = [start]
    if before:
        ids += tok(" ".join(before), add_special_tokens=False).input_ids + [start]
    if context:
        ids += tok(" ".join(context), add_special_tokens=False).input_ids
    return ids


class WordScorer:
    """Ranks a fixed list of candidate words by how likely each is to come next.

    model_name  a Hugging Face causal LM, e.g. HuggingFaceTB/SmolLM2-135M
    words       the candidate words (lowercase units); only these are ever suggested
    adapter     optional LoRA adapter folder from finetune_lm.py, merged in
    """

    def __init__(self, model_name: str, words: list[str], device: str | None = None,
                 dtype: torch.dtype = torch.float32, adapter: str | None = None):
        self.device = device or best_device()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.model = model.to(self.device).eval()
        self.words = list(words)
        # pieces for each word mid-message (" pizza") and at the start of a message ("pizza")
        self.pieces = {
            "mid": [self.tok(" " + w, add_special_tokens=False).input_ids for w in self.words],
            "start": [self.tok(w, add_special_tokens=False).input_ids for w in self.words],
        }
        self.groups = {where: self._group(p) for where, p in self.pieces.items()}
        self.word_array = np.array(self.words)
        self._masks: dict[str, np.ndarray] = {}
        self._state = None  # (context, where, cache, bound, exact, known, p_knn) for the last context
        self.knn, self.knn_lam = None, 0.0
        self.before: list[str] = []  # previous message in the conversation, read before this one

    def set_before(self, before: list[str] | None):
        """Read this previous message (units) before the message being typed; None or [] for none."""
        before = list(before or [])
        if before != self.before:
            self.before, self._state = before, None

    def use_knn(self, datastore, lam: float):
        """Mix the datastore's votes in: p = lam * p_knn + (1 - lam) * p_lm.
        datastore None turns it off."""
        self.knn, self.knn_lam = datastore, lam
        self._state = None

    def context_ids(self, context: list[str]) -> list[int]:
        """Token ids the model reads for this message so far (after self.before, if set)."""
        return context_ids(self.tok, context, self.before)

    @torch.no_grad()
    def hidden_states(self, context: list[str]) -> torch.Tensor:
        """The model's last-layer vector at every token of the message so far
        (one row per token of context_ids), as the kNN datastore stores them."""
        ids = torch.tensor([self.context_ids(context)], device=self.device)
        return self.model(ids, output_hidden_states=True).hidden_states[-1][0]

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
        """How many candidate words take more than one piece (the slow ones to score)."""
        return sum(len(idx) for idx, _ in self.groups[where][1].values())

    def _context_pass(self, context: list[str]):
        """Run the model over the message so far. Returns whether the next word is
        at the start of the message or mid-message, and the model output (its
        next-piece logits and key-value cache)."""
        where = "mid" if context else "start"
        ids = self.context_ids(context)
        return where, self.model(torch.tensor([ids], device=self.device), use_cache=True,
                                 output_hidden_states=self.knn is not None)

    def _score_rest(self, cache, pieces: torch.Tensor) -> torch.Tensor:
        """Sum of log P(piece_i | context, earlier pieces) for pieces 2..n, per row."""
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(len(pieces))
        o = self.model(pieces[:, :-1], past_key_values=c, use_cache=False)
        logp = torch.log_softmax(o.logits.float(), -1)
        return logp.gather(-1, pieces[:, 1:].unsqueeze(-1)).squeeze(-1).sum(-1)

    @torch.no_grad()
    def top(self, context: list[str], partial: str, k: int) -> list[str]:
        """The k most likely words that start with `partial`, best first.

        Same answer as ranking scores() (mixed with the kNN votes if on), but
        only scores the multi-piece words that could make the top k. Reuses
        work while the context stays the same.
        """
        if self._state is None or self._state[0] != tuple(context):
            where, out = self._context_pass(context)
            first, _ = self.groups[where]
            bound = torch.log_softmax(out.logits[0, -1].float(), -1)[first].cpu().numpy()
            known = np.array([len(p) == 1 for p in self.pieces[where]])
            p_knn = self.knn.probs(out.hidden_states[-1][0, -1]) if self.knn is not None else None
            self._state = (tuple(context), where, out.past_key_values, bound, bound.copy(), known, p_knn)
        _, where, cache, bound, exact, known, p_knn = self._state

        def mixed(logp, idx):
            """log of lam * p_knn + (1 - lam) * p_lm; grows with logp, so a bound stays a bound."""
            if p_knn is None:
                return logp
            lam = self.knn_lam
            return np.log(lam * p_knn[idx] + (1 - lam) * np.exp(logp))

        def score(idx):
            """Exact scores for these words, one pass per piece count."""
            by_len = defaultdict(list)
            for i in idx:
                by_len[len(self.pieces[where][i])].append(i)
            for group in by_len.values():
                for s in range(0, len(group), BATCH):
                    b = group[s:s + BATCH]
                    pieces = torch.tensor([self.pieces[where][i] for i in b], device=self.device)
                    exact[b] = bound[b] + self._score_rest(cache, pieces).cpu().numpy()
                    known[b] = True

        if partial not in self._masks:
            self._masks[partial] = np.char.startswith(self.word_array, partial)
        cand = np.nonzero(self._masks[partial])[0]
        if p_knn is not None:  # the neighbors' words: few, and their mix isn't monotone, so score them
            score(cand[~known[cand] & (p_knn[cand] > 0)])
        # Any unscored word whose first-piece bound beats the k-th best known score
        # could make the top k: score all of them in one pass per piece count.
        kc = cand[known[cand]]
        known_vals = np.sort(mixed(exact[kc], kc))[::-1]
        kth = known_vals[k - 1] if len(known_vals) >= k else -np.inf
        score(cand[~known[cand] & (mixed(bound[cand], cand) > kth)])
        # unscored words left have bound <= kth, so they can't beat the top k
        val = np.where(known[cand], mixed(exact[cand], cand), -np.inf)
        return [self.words[i] for i in cand[np.argsort(-val, kind="stable")[:k]]]

    @torch.no_grad()
    def scores(self, context: list[str], first_piece_only: bool = False) -> torch.Tensor:
        """log P(word | context) for every word, in self.words order.

        first_piece_only scores each word by its first piece alone (an upper
        bound, used to time the cheap part).
        """
        where, out = self._context_pass(context)
        first, multi = self.groups[where]
        scores = torch.log_softmax(out.logits[0, -1].float(), -1)[first]
        if first_piece_only:
            return scores.cpu()

        for idx, pieces in multi.values():
            for s in range(0, len(idx), BATCH):
                scores[idx[s:s + BATCH]] += self._score_rest(out.past_key_values, pieces[s:s + BATCH])
        return scores.cpu()
