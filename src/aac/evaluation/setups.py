"""Build prediction setups by name, all from train data only.

    phrase_bank            her phrase bank alone
    unigram                her most frequent words (sanity baseline)
    phrase_bank+unigram:4  both on one grid, 4 of the k slots for phrases
"""

from __future__ import annotations

import re

import pandas as pd

from ..phrases import HALF_LIFE_DAYS, MIN_COUNT, build_phrase_bank
from .predictors import Mixed, PhraseBank, Predictor, Unigram


def build_setups(names: list[str], train: pd.DataFrame, min_count: int = MIN_COUNT,
                 half_life_days: float | None = HALF_LIFE_DAYS) -> list[Predictor]:
    phrases, _ = build_phrase_bank(train, half_life_days=half_life_days, min_count=min_count)
    base = {"phrase_bank": PhraseBank(phrases.to_dict("records")),
            "unigram": Unigram(train["text"].fillna(""))}

    out = []
    for name in names:
        m = re.fullmatch(r"(\w+)\+(\w+):(\d+)", name)
        if m and m[1] in base and m[2] in base:
            out.append(Mixed(base[m[1]], base[m[2]], int(m[3])))
        elif name in base:
            out.append(base[name])
        else:
            raise ValueError(f"Unknown setup {name!r}. Known: {', '.join(base)}, or a+b:N")
    return out
