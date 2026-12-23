"""Hand-counted checks of the typing simulation. Every result depends on these rules."""

from aac.evaluation import Mixed, PhraseBank, Suggestion, Unigram, simulate, typing_taps
from aac.evaluation.predictors import word
from aac.text import units


class Fixed:
    """Returns the given suggestions whose first unit starts with the typed letters."""

    name = "fixed"

    def __init__(self, *texts, min_partial=0):
        self.sugg = [Suggestion(t, tuple(units(t))) for t in texts]
        self.min_partial = min_partial

    def predict(self, context, partial, k):
        if len(partial) < self.min_partial:
            return []
        return [s for s in self.sugg if s.units[0].startswith(partial)][:k]


def phrase_bank(tmp_path, *texts):
    path = tmp_path / "phrases.csv"
    rows = ["key,text,count,score"] + [f"k{i},{t},2,{len(texts) - i}" for i, t in enumerate(texts)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return PhraseBank.from_csv(path)


def test_typing_taps_counts_letters_and_spaces():
    assert typing_taps(units("In the mail")) == 2 + 3 + 4 + 2


def test_emoji_are_not_scored():
    assert units("Good night 😴😘🌙") == ["good", "night"]
    assert typing_taps(units("❤️❤️❤️ love you")) == 4 + 1 + 3


def test_phrase_with_other_emoji_still_matches(tmp_path):
    bank = phrase_bank(tmp_path, "Good night 💤🌙😴")
    r = simulate(units("Good night 😴😘🌙"), bank, k=10)
    assert (r.taps, r.phrase_picks) == (1, 1)


def test_no_predictions_means_typing_everything():
    r = simulate(units("in the mail"), Fixed(), k=10)
    assert r.taps == r.baseline == 11


def test_phrase_at_message_start_is_one_tap(tmp_path):
    r = simulate(units("In the mail"), phrase_bank(tmp_path, "In the mail"), k=10)
    assert (r.taps, r.phrase_picks) == (1, 1)


def test_phrase_matches_mid_message_by_prefix(tmp_path):
    bank = phrase_bank(tmp_path, "Charlotte I need a hug 🫂")
    assert bank.predict(["charlotte", "i"], "n", 10)[0].units == ("need", "a", "hug")
    assert bank.predict(["charlotte", "you"], "", 10) == []


def test_partial_phrase_is_never_picked(tmp_path):
    bank = phrase_bank(tmp_path, "Charlotte I need a hug 🫂")
    r = simulate(units("Charlotte I need a nap"), bank, k=10)
    assert r.taps == r.baseline and r.picks == 0


def test_core_row_is_always_available():
    # "yes" from the core row (trailing space free), then type "please"
    r = simulate(units("yes please"), Fixed(), k=10)
    assert (r.baseline, r.taps) == (10, 1 + 6)


def test_pick_only_when_it_saves_taps():
    # "a" at the end costs 1 tap typed; picking it saves nothing
    assert simulate(units("a"), Fixed("a"), k=10).picks == 0
    # mid-message, picking "a" also covers the space: 1 tap instead of 2
    assert simulate(units("a cat"), Fixed("a"), k=10).taps == 1 + 3


def test_refresh_word_keeps_suggestions_for_the_whole_word():
    p = Fixed("need", min_partial=1)  # only suggests once a letter is typed
    assert simulate(units("need"), p, k=10, refresh="letter").taps == 2  # "n", pick
    assert simulate(units("need"), p, k=10, refresh="word").taps == 4    # never refreshed


def test_k_limits_what_is_shown():
    p = Fixed("tea", "toe", "three")
    assert simulate(units("three"), p, k=3).taps == 1      # shown right away
    assert simulate(units("three"), p, k=2).taps == 2 + 1  # shown once "th" filters the list


def test_mixed_fills_empty_phrase_slots_with_words(tmp_path):
    bank = phrase_bank(tmp_path, "good night", "good morning")
    words = Unigram(["go go go goal good"])
    m = Mixed(bank, words, phrase_slots=4)
    out = m.predict([], "go", 5)
    assert [s.text for s in out[:2]] == ["good night", "good morning"]
    assert [s.units for s in out[2:]] == [("go",), ("goal",), ("good",)]  # 2 phrases free 2 slots
    assert len(Mixed(bank, words, phrase_slots=1).predict([], "go", 3)) == 3


def test_word_helper():
    assert word("hi") == Suggestion("hi", ("hi",))
