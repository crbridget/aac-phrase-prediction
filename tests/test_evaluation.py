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


def test_time_model_charges_a_look_per_changed_list():
    from aac.evaluation.harness import (ITEM_SECONDS, LOOK_SECONDS, TAP_SECONDS, seconds,
                                        time_saved)
    # "go home": nothing typed, both shown: picks "go" (1 tap, 1 look at 2 items); the
    # list changes, both shown again: picks "home" (1 tap, 1 look at 2 items).
    # Typing every letter: 2 + 1 + 4 = 7 taps.
    r = simulate(units("go home"), Fixed("go", "home"), k=10, core=[])
    assert (r.taps, r.looks, r.look_items) == (2, 2, 4)
    expected = 2 * TAP_SECONDS + 2 * LOOK_SECONDS + 4 * ITEM_SECONDS
    assert seconds(r) == expected
    assert time_saved([r]) == round(1 - expected / (7 * TAP_SECONDS), 4)


def test_time_model_no_look_when_nothing_shown():
    r = simulate(units("hi"), Fixed(), k=10, core=[])
    assert (r.taps, r.looks) == (2, 0)
    from aac.evaluation.harness import time_saved
    assert time_saved([r]) == 0.0


def test_previous_message_settings():
    from aac.evaluation.predictors import previous_message
    reply = {"text": "yes", "prev_text": "Are you coming?", "prev_is_her": 0}
    own = {"text": "and pizza", "prev_text": "I want pasta", "prev_is_her": 1}
    first = {"text": "hi", "prev_text": float("nan"), "prev_is_her": None}
    assert previous_message(reply, "none") == []
    assert previous_message(reply, "partner") == ["are", "you", "coming"]
    assert previous_message(own, "partner") == []
    assert previous_message(own, "any") == ["i", "want", "pasta"]
    assert previous_message(first, "any") == []


def test_mixed_passes_begin_on():
    class Recorder(Fixed):
        def begin(self, message):
            self.seen = message
    words = Recorder("hi")
    m = {"text": "hi", "prev_text": "hello", "prev_is_her": 0}
    Mixed(Fixed(), words, 2).begin(m)
    assert words.seen is m
