"""Checks of the Kneser-Ney n-gram and its predictor wrapper."""

import numpy as np
import pytest

from aac.evaluation.predictors import LanguageModel
from aac.models.ngram import EOS, Blend, KneserNey

TEXTS = ["I want pizza", "I want pizza", "I want pizza", "I want juice",
         "I need a hug", "I need help", "you want pizza", "Good night"]


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_distributions_sum_to_one(order):
    m = KneserNey(TEXTS, order=order, vocab=["zebra"] + [w for t in TEXTS for w in t.lower().split()])
    for context in [[], ["i"], ["i", "want"], ["i", "need"], ["never", "seen"], ["good", "night"]]:
        p = m.distribution(m.history(context))
        assert p.shape == (len(m.vocab),)
        assert np.isclose(p.sum(), 1.0)
        assert (p > 0).all()  # every vocabulary word gets some probability


def test_context_changes_the_ranking():
    m = KneserNey(TEXTS, order=3)
    assert m.prob("pizza", ["i", "want"]) > m.prob("juice", ["i", "want"])
    assert m.prob("hug", ["i", "need", "a"]) > m.prob("pizza", ["i", "need", "a"])
    assert m.prob("want", ["i"]) > m.prob("night", ["i"])
    assert m.prob(EOS, ["i", "want", "pizza"]) > 0.5  # messages end after "pizza"


def test_history_is_padded_and_cut():
    m = KneserNey(TEXTS, order=3)
    assert m.history([]) == ("<s>", "<s>")
    assert m.history(["a", "b", "c"]) == ("b", "c")


def test_words_outside_the_vocab_are_skipped():
    m = KneserNey(["I want pizza"], order=2, vocab=["i", "want"])
    assert "pizza" not in m.index
    assert np.isclose(m.distribution(m.history(["i"])).sum(), 1.0)


def test_blend_weights_the_models():
    vocab = {w for t in TEXTS + ["hello friend"] for w in t.lower().split()}
    a = KneserNey(TEXTS, order=2, vocab=vocab)
    b = KneserNey(["hello friend"] * 5, order=2, vocab=vocab)
    mix = Blend([a, b], [0.5, 0.5])
    p = mix.distribution(("hello",))
    assert np.isclose(p.sum(), 1.0)
    expected = 0.5 * a.distribution(a.history(["hello"])) + 0.5 * b.distribution(b.history(["hello"]))
    assert np.allclose(p, expected)
    assert Blend([a, b], [1.0, 0.0]).distribution(("i",)) is not None


def test_predictor_filters_by_letters_typed():
    lm = LanguageModel(KneserNey(TEXTS, order=3), "ngram")
    assert lm.predict(["i", "want"], "", 1)[0].units == ("pizza",)
    assert [s.text for s in lm.predict(["i", "want"], "j", 3)] == ["juice"]
    assert all(s.text != EOS for s in lm.predict([], "", 100))
