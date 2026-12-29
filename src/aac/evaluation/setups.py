"""Build prediction setups by name, all from training data only.

    phrase_bank            her phrase bank alone
    unigram                her most frequent words (sanity baseline)
    ngram_aac              Kneser-Ney n-gram on the AAC corpus (Imagine train)
    ngram_her              Kneser-Ney n-gram on her train messages
    ngram_blend            lam * ngram_her + (1 - lam) * ngram_aac
    lm                     a neural LM (LM_MODEL), or with lm_adapter, a fine-tuned one
    lm_knn                 lm mixed with a kNN datastore of her train messages
                           (models.knn), weight knn_lam on the kNN votes

The lm setups can read the previous message in the conversation first
(lm_context: none, partner or any; see predictors.previous_message).
    phrase_bank+ngram_blend:4   phrases and words on one grid, 4 of the k slots for phrases

The n-grams share one vocabulary (her train words plus the AAC corpus's), so
they can be blended; the lm setup ranks the same words. Names in results
carry the settings, e.g. ngram3_blend0.3, lm_smollm2-135m, lm_<adapter folder>,
lm_<adapter folder>_knn0.3, or ..._ctxpartner.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from ..models.ngram import Blend, KneserNey
from ..phrases import HALF_LIFE_DAYS, MIN_COUNT, build_phrase_bank
from ..text import units
from .predictors import LanguageModel, Mixed, PhraseBank, Predictor, SubwordLM, Unigram

NGRAM_ORDER = 3      # tuned on val: 2, 3 and 4 score the same
BLEND_LAMBDA = 0.9  # weight on her n-gram; tuned on val (0.2-0.9 all within 0.5 points)
LM_MODEL = "HuggingFaceTB/SmolLM2-135M"  # the only one fast enough (bench_lm_speed.py)
# the fine-tuned adapter the scripts use by default, relative to the repo root;
# made by `finetune_lm.py --her` (models/ is kept out of git)
LM_ADAPTER = "models/lora/smollm2-135m_imagine+her_r16_lr0.0002"
KNN_LAMBDA = 0.3  # weight on the kNN votes; tune with tune_knn.py
MIXED_RE = re.compile(r"(\w+)\+(\w+):(\d+)")


def shared_vocab(her_texts, aac_texts) -> list[str]:
    """Every word in her train messages and the AAC corpus: what any setup can suggest."""
    return sorted({u for t in list(her_texts) + list(aac_texts) for u in units(t)})


def ngram_models(her_texts, aac_texts, order: int):
    """Her n-gram and the AAC n-gram over one shared vocabulary."""
    vocab = shared_vocab(her_texts, aac_texts)
    return KneserNey(her_texts, order, vocab), KneserNey(aac_texts, order, vocab)


def word_predictor(name: str, models, order: int, lam: float) -> Predictor:
    """The ngram_her, ngram_aac or ngram_blend predictor from (her, aac) models."""
    her, aac = models
    if name == "ngram_her":
        return LanguageModel(her, f"ngram{order}_her")
    if name == "ngram_aac":
        return LanguageModel(aac, f"ngram{order}_aac")
    return LanguageModel(Blend([her, aac], [lam, 1 - lam]), f"ngram{order}_blend{lam:g}")


def lm_predictor(train, aac, lm_model: str, lm_adapter: str | None,
                 knn_lam: float | None, context: str = "none") -> Predictor:
    """The neural LM over the shared vocabulary; with knn_lam, mixed with a kNN
    datastore of the train messages; with context, reading the previous message."""
    from ..models.lm import WordScorer  # imports torch: only when needed
    vocab = shared_vocab(train["text"].fillna(""), aac["text"].fillna(""))
    if lm_adapter:  # fine-tuned: the adapter knows its base model
        config = json.loads((Path(lm_adapter) / "adapter_config.json").read_text())
        lm_model = config["base_model_name_or_path"]
        name = f"lm_{Path(lm_adapter).name}"
    else:
        name = f"lm_{lm_model.split('/')[-1].lower()}"
    scorer = WordScorer(lm_model, vocab, adapter=lm_adapter)
    if knn_lam is not None:
        from ..models.knn import Datastore
        scorer.use_knn(Datastore(scorer, train["text"].fillna("")), knn_lam)
        name += f"_knn{knn_lam:g}"
    if context != "none":
        name += f"_ctx{context}"
    return SubwordLM(scorer, name, context)


def build_setups(names: list[str], train: pd.DataFrame, min_count: int = MIN_COUNT,
                 half_life_days: float | None = HALF_LIFE_DAYS, aac: pd.DataFrame | None = None,
                 order: int = NGRAM_ORDER, lam: float = BLEND_LAMBDA,
                 lm_model: str = LM_MODEL, lm_adapter: str | None = None,
                 knn_lam: float = KNN_LAMBDA, lm_context: str = "none") -> list[Predictor]:
    """train: her train split. aac: the AAC training messages (a text column),
    needed only for the ngram and lm setups. The kNN datastore uses `train`."""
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
    for n in {"lm", "lm_knn"} & set(parts):
        if aac is None:
            raise ValueError("the lm setups need the AAC corpus for their word list: run clean_aac_corpus.py")
        base[n] = lm_predictor(train, aac, lm_model, lm_adapter,
                               knn_lam if n == "lm_knn" else None, lm_context)

    out = []
    for name in names:
        m = MIXED_RE.fullmatch(name)
        if m and m[1] in base and m[2] in base:
            out.append(Mixed(base[m[1]], base[m[2]], int(m[3])))
        elif name in base:
            out.append(base[name])
        else:
            raise ValueError(f"Unknown setup {name!r}. Known: phrase_bank, unigram, "
                             "ngram_aac, ngram_her, ngram_blend, lm, lm_knn, or a+b:N")
    return out
