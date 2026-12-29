"""Simulate her typing each message with a predictor, and score it.

Rules (decided before any results, 2026-12-23):

- Messages are scored on what the app would speak: words and numbers
  (text.units). Emoji are dropped, since speech strips them.
- Taps: 1 per letter, digit, space, or suggestion pick. A pick adds its
  trailing space for free. The speak button isn't counted.
- A suggestion can be picked only if it matches the next units of the
  message exactly; no backspacing is simulated.
- The core row (CORE_WORDS) can be tapped at any time, on top of the k
  prediction buttons.
- The typist is perfect: whenever a shown suggestion matches and saves
  taps, it picks the one that inserts the most.
- refresh="letter": suggestions update after every tap.
  refresh="word": suggestions update only at the start of each word and
  stay the same while its letters are typed.

Keystroke savings rate (KSR) = 1 - taps / taps typing every letter,
summed over messages. Top-k accuracy: at each word, with the true words
before it, is that word the start of one of the k suggestions? The
core row is not part of top-k accuracy.

Replies: messages whose previous message came from the other person (she's
answering them) are also scored on their own (ksr_reply, time_saved_reply),
to see what reading the conversation adds. Predictors with begin() get each
message's row first, so they can read the previous message.

Time saved (secondary, added 2026-12-28): KSR treats reading the
suggestions as free, but studies of word prediction with motor-impaired
users (Koester & Levine 1994, 1996) found the time spent reading them
can cancel the taps saved. So each time the suggestions change she is
charged a look at them:

    seconds   = taps * TAP_SECONDS + looks * (LOOK_SECONDS + shown * ITEM_SECONDS)
    time saved = 1 - seconds / (taps typing every letter * TAP_SECONDS)

With refresh="letter" the list changes before every tap, so there's a look
before every tap; with refresh="word", one per word. The core row never
changes, so it costs no looks. The timings are placeholders from the
literature (about 150 ms per extra suggestion) until the pilot measures
hers; what matters is the ratio of looking to tapping, so they can be
changed in one place.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

from ..text import units
from .predictors import Predictor, Suggestion, word

CORE_WORDS = ("yes", "no", "want", "help", "stop")
CORE = [word(w) for w in CORE_WORDS]

TAP_SECONDS = 1.5    # one tap for her; placeholder until the pilot measures it
LOOK_SECONDS = 0.5   # to look at the suggestion area at all
ITEM_SECONDS = 0.15  # per suggestion shown, to read it


def typing_taps(us: list[str]) -> int:
    """Taps to type a whole message with no predictions: letters plus spaces."""
    return sum(len(u) for u in us) + len(us) - 1 if us else 0


@dataclass
class MessageResult:
    taps: int = 0
    baseline: int = 0
    picks: int = 0
    phrase_picks: int = 0  # picks that inserted more than one unit
    word_hits: int = 0
    word_positions: int = 0
    looks: int = 0       # times the suggestions changed and she read them
    look_items: int = 0  # suggestions shown, summed over those looks
    ms: list[float] = field(default_factory=list)


def timed_predict(predictor: Predictor, context, partial, k, ms: list[float]) -> list[Suggestion]:
    t0 = time.perf_counter()
    out = predictor.predict(context, partial, k)[:k]
    ms.append((time.perf_counter() - t0) * 1000)
    return out


def simulate(us: list[str], predictor: Predictor, k: int, refresh: str = "letter",
             core: list[Suggestion] = CORE) -> MessageResult:
    r = MessageResult(baseline=typing_taps(us))
    n, i, typed = len(us), 0, 0  # typed: letters of us[i] typed so far
    shown: list[Suggestion] = []
    while i < n:
        tok = us[i]
        if refresh == "letter" or typed == 0:
            shown = timed_predict(predictor, us[:i], tok[:typed], k, r.ms)
            if shown:
                r.looks += 1
                r.look_items += len(shown)

        # the matching suggestion that inserts the most
        best = None
        for s in shown + core:
            L = len(s.units)
            if us[i:i + L] == list(s.units) and (best is None or L > len(best.units)):
                best = s
        if best is not None:
            L = len(best.units)
            span = us[i:i + L]
            # letters left in this word, the rest of the span, and the space after it
            by_hand = typing_taps(span) - typed + (1 if i + L < n else 0)
            if by_hand > 1:
                r.taps += 1
                r.picks += 1
                r.phrase_picks += L > 1
                i, typed = i + L, 0
                continue

        # type one more letter, and the space once the word is done
        r.taps += 1
        typed += 1
        if typed == len(tok):
            i, typed = i + 1, 0
            r.taps += 1 if i < n else 0
    return r


def seconds(r: MessageResult) -> float:
    """Estimated time for the message with suggestions (see the module docstring)."""
    return r.taps * TAP_SECONDS + r.looks * LOOK_SECONDS + r.look_items * ITEM_SECONDS


def time_saved(rs: list[MessageResult]) -> float | None:
    """1 - time with suggestions / time typing every letter, summed over messages."""
    base = sum(r.baseline for r in rs) * TAP_SECONDS
    return round(1 - sum(seconds(r) for r in rs) / base, 4) if base else None


def is_reply(message: dict) -> bool:
    """Did the other person send the message just before this one?"""
    prev = message.get("prev_text")
    return isinstance(prev, str) and bool(prev.strip()) and \
        str(message.get("prev_is_her")).lower() not in ("1", "true")


def word_accuracy(us: list[str], predictor: Predictor, k: int, r: MessageResult) -> None:
    """Top-k next-word accuracy at each word, given the true words before it."""
    for i, u in enumerate(us):
        shown = timed_predict(predictor, us[:i], "", k, [])
        r.word_positions += 1
        r.word_hits += any(s.units[:1] == (u,) for s in shown)


def ksr(rs: list[MessageResult]) -> float | None:
    base = sum(r.baseline for r in rs)
    return round(1 - sum(r.taps for r in rs) / base, 4) if base else None


def accuracy(rs: list[MessageResult]) -> float | None:
    pos = sum(r.word_positions for r in rs)
    return round(sum(r.word_hits for r in rs) / pos, 4) if pos else None


def evaluate(predictor: Predictor, messages: list[dict], k: int, refresh: str):
    """messages: dicts with id, text and seen_in_train (0/1).

    Returns (summary row, per-message rows).
    """
    per, rows = [], []
    for m in messages:
        us = units(m["text"])
        if not us:
            continue
        if hasattr(predictor, "begin"):
            predictor.begin(m)
        r = simulate(us, predictor, k, refresh)
        word_accuracy(us, predictor, k, r)
        per.append((m, r))
        rows.append({
            "id": m["id"], "seen_in_train": m["seen_in_train"], "reply": is_reply(m),
            "text": m["text"],
            "taps": r.taps, "baseline_taps": r.baseline,
            "ksr": round(1 - r.taps / r.baseline, 4),
            "picks": r.picks, "phrase_picks": r.phrase_picks,
            "looks": r.looks, "seconds": round(seconds(r), 2),
            "baseline_seconds": r.baseline * TAP_SECONDS,
            "word_hits": r.word_hits, "word_positions": r.word_positions,
        })

    seen = [r for m, r in per if int(m["seen_in_train"])]
    new = [r for m, r in per if not int(m["seen_in_train"])]
    every = [r for _, r in per]
    reply = [r for m, r in per if is_reply(m)]
    ms = [x for r in every for x in r.ms]
    summary = {
        "setup": predictor.name, "k": k, "refresh": refresh,
        "n_messages": len(every), "n_seen": len(seen), "n_new": len(new), "n_reply": len(reply),
        "ksr_all": ksr(every), "ksr_seen": ksr(seen), "ksr_new": ksr(new),
        "time_saved_all": time_saved(every), "time_saved_seen": time_saved(seen),
        "time_saved_new": time_saved(new),
        "ksr_reply": ksr(reply), "time_saved_reply": time_saved(reply),
        "acc_all": accuracy(every), "acc_seen": accuracy(seen), "acc_new": accuracy(new),
        "taps": sum(r.taps for r in every), "baseline_taps": sum(r.baseline for r in every),
        "phrase_picks": sum(r.phrase_picks for r in every),
        "median_ms": round(statistics.median(ms), 3) if ms else None,
        "p95_ms": round(statistics.quantiles(ms, n=20)[-1], 3) if len(ms) > 1 else None,
    }
    return summary, rows
