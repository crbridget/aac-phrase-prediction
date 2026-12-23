"""Build prediction setups by name, all from training data only.

    phrase_bank            her phrase bank alone
    unigram                her most frequent words (sanity baseline)
    ngram_aac              Kneser-Ney n-gram on the AAC corpus (Imagine train)
    ngram_her              Kneser-Ney n-gram on her train messages
    ngram_blend            lam * ngram_her + (1 - lam) * ngram_aac
    phrase_bank+ngram_blend:4   phrases and words on one grid, 4 of the k slots for phrases

The n-grams share one vocabulary (her train words plus the AAC corpus's), so
they can be blended. Their names in results carry the settings, e.g.
ngram3_blend0.3.
"""

from __future__ import annotations

import re

import pandas as pd

from ..models.ngram import Blend, KneserNey
from ..phrases import HALF_LIFE_DAYS, MIN_COUNT, build_phrase_bank
from ..text import units
from .predictors import LanguageModel, Mixed, PhraseBank, Predictor, Unigram

NGRAM_ORDER = 3      # tuned on val: 2, 3 and 4 score the same
BLEND_LAMBDA = 0.9  # weight on her n-gram; tuned on val (0.2-0.9 all within 0.5 points)
MIXED_RE = re.compile(r"(\w+)\+(\w+):(\d+)")


def ngram_models(her_texts, aac_texts, order: int):
    """Her n-gram and the AAC n-gram over one shared vocabulary."""
    vocab = {u for t in list(her_texts) + list(aac_texts) for u in units(t)}
    return KneserNey(her_texts, order, vocab), KneserNey(aac_texts, order, vocab)


def word_predictor(name: str, models, order: int, lam: float) -> Predictor:
    her, aac = models
    if name == "ngram_her":
        return LanguageModel(her, f"ngram{order}_her")
    if name == "ngram_aac":
        return LanguageModel(aac, f"ngram{order}_aac")
    return LanguageModel(Blend([her, aac], [lam, 1 - lam]), f"ngram{order}_blend{lam:g}")


def build_setups(names: list[str], train: pd.DataFrame, min_count: int = MIN_COUNT,
                 half_life_days: float | None = HALF_LIFE_DAYS, aac: pd.DataFrame | None = None,
                 order: int = NGRAM_ORDER, lam: float = BLEND_LAMBDA) -> list[Predictor]:
    """train: her train split. aac: the AAC training messages (a text column),
    needed only for the ngram setups."""
    parts = [p for n in names for p in (MIXED_RE.fullmatch(n).groups()[:2]
                                        if MIXED_RE.fullmatch(n) else [n])]
    base: dict[str, Predictor] = {}
    if "phrase_bank" in parts:
        phrases, _ = build_phrase_bank(train, half_life_days=half_life_days, min_count=min_count)
        base["phrase_bank"] = PhraseBank(phrases.to_dict("records"))
    if "unigram" in parts:
        base["unigram"] = Unigram(train["text"].fillna(""))
    ngram_names = [p for p in parts if p in ("ngram_her", "ngram_aac", "ngram_blend")]
    if ngram_names:
        if aac is None:
            raise ValueError("ngram setups need the AAC corpus: run clean_aac_corpus.py")
        models = ngram_models(train["text"].fillna(""), aac["text"].fillna(""), order)
        for n in set(ngram_names):
            base[n] = word_predictor(n, models, order, lam)

    out = []
    for name in names:
        m = MIXED_RE.fullmatch(name)
        if m and m[1] in base and m[2] in base:
            out.append(Mixed(base[m[1]], base[m[2]], int(m[3])))
        elif name in base:
            out.append(base[name])
        else:
            raise ValueError(f"Unknown setup {name!r}. Known: phrase_bank, unigram, "
                             "ngram_aac, ngram_her, ngram_blend, or a+b:N")
    return out
