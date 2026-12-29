"""Load the data and build the app's predictor.

Two modes:

    private   her real messages: the phrase bank and word list use all of
              them, and the LM adapter was fine-tuned on her train split.
              For her, on this computer only.
    public    no private data at all: the phrase bank comes from the fake
              sample (sample/messages.csv) and the LM adapter was fine-tuned
              on the public Imagine AAC corpus only. Safe to show anyone.

Both use Imagine train for the general word list. If the LM adapter for the
mode hasn't been trained, it falls back to the n-gram setup.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..evaluation.predictors import Mixed, PhraseBank, Predictor
from ..evaluation.setups import LM_ADAPTER, build_setups

ROOT = Path(__file__).resolve().parents[3]
MODES = ("private", "public")
SETUP = "phrase_bank+lm:4"                 # the main setup (see results/)
FALLBACK_SETUP = "phrase_bank+ngram_blend:4"
ADAPTERS = {
    "private": LM_ADAPTER,                                     # Imagine + her train messages
    "public": "models/lora/smollm2-135m_imagine_r16_lr0.0002",  # Imagine only
}


def her_messages(mode: str, train_only: bool = False) -> pd.DataFrame:
    """Her text messages (private) or the fake sample's (public)."""
    if mode == "public":
        m = pd.read_csv(ROOT / "sample" / "messages.csv")
    elif train_only:
        return pd.read_csv(ROOT / "data" / "splits" / "train.csv")
    else:
        m = pd.read_csv(ROOT / "data" / "processed" / "messages.csv")
    is_her = m["is_her"].astype(str).str.lower().isin(["1", "true"])
    return m[is_her & (m["kind"] == "text")][["id", "timestamp", "text"]]


def aac_messages() -> pd.DataFrame:
    """Imagine train: the public AAC corpus, for the general word list."""
    path = ROOT / "data" / "external" / "imagine.csv"
    if not path.exists():
        raise SystemExit("Missing data/external/imagine.csv: run scripts/clean_aac_corpus.py first.")
    aac = pd.read_csv(path)
    return aac[aac["split"] == "train"]


def build_predictor(mode: str, setup: str | None = None,
                    train_only: bool = False) -> tuple[Predictor, int]:
    """The predictor for this mode, and how many phrases its phrase bank has.

    setup: a setup name (see evaluation/setups.py); default the main one,
    or the n-gram one if the mode's LM adapter is missing.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    adapter = ROOT / ADAPTERS[mode]
    if setup is None:
        setup = SETUP if adapter.exists() else FALLBACK_SETUP
        if not adapter.exists():
            print(f"No LM adapter at {ADAPTERS[mode]} (scripts/finetune_lm.py); "
                  f"using {FALLBACK_SETUP}.")
    her = her_messages(mode, train_only)
    predictor, = build_setups([setup], her, aac=aac_messages(),
                              lm_adapter=str(adapter) if adapter.exists() else None)
    phrases = predictor.phrases if isinstance(predictor, Mixed) else predictor
    n_phrases = len(phrases.phrases) if isinstance(phrases, PhraseBank) else 0
    predictor.predict([], "", 10)  # warm up, so the first tap isn't slow
    return predictor, n_phrases
