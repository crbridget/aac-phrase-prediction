"""Evaluation harness: simulate her typing test messages with each setup.

    predictors.py  the predict() interface, PhraseBank, Unigram, Mixed
    harness.py     typing simulation, keystroke savings, top-k accuracy, timing
"""

from .harness import CORE_WORDS, evaluate, simulate, typing_taps
from .predictors import Mixed, PhraseBank, Predictor, Suggestion, Unigram

__all__ = ["CORE_WORDS", "Mixed", "PhraseBank", "Predictor", "Suggestion", "Unigram",
           "evaluate", "simulate", "typing_taps"]
