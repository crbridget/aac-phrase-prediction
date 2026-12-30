"""A log of how she really uses the app, in a local SQLite file.

The evaluation harness simulates a perfect typist. This log records the real
thing: every tap, what she picked, and how long each message took. That gives
real keystroke savings, and the seconds per tap that the harness has to guess
(TAP_SECONDS).

It is off unless the app starts with --log. The file lives in data/, which is
gitignored, and never leaves this computer. It holds what she said, so treat it
like her messages.

Three tables:
    sessions   one row per server start: which mode and prediction setup ran
    messages   one row per message: its text, taps, and the time it took
    events     one row per tap: a letter, space, undo, pick, core word or speak
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from ..text import units
from .schemas import LogRequest, UsageSummary

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY,
    started_at  TEXT NOT NULL,        -- UTC, ISO 8601
    mode        TEXT NOT NULL,        -- private or public
    setup       TEXT NOT NULL         -- the prediction setup's name
);
CREATE TABLE IF NOT EXISTS messages (
    id             INTEGER PRIMARY KEY,
    session_id     INTEGER NOT NULL REFERENCES sessions(id),
    started_at     TEXT NOT NULL,     -- her first tap
    text           TEXT NOT NULL,     -- what she said (or had typed, if never spoken)
    words          INTEGER NOT NULL,
    spoken         INTEGER NOT NULL,  -- 1 if she pressed Speak, 0 if she cleared it
    taps           INTEGER NOT NULL,  -- every tap except Speak
    baseline_taps  INTEGER NOT NULL,  -- taps to type every letter and space
    seconds        REAL,              -- first tap to first Speak; NULL if not spoken
    slots          INTEGER NOT NULL   -- suggestions on screen: 5 or 10
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY,
    message_id  INTEGER NOT NULL REFERENCES messages(id),
    ms          INTEGER NOT NULL,     -- since her first tap of the message
    kind        TEXT NOT NULL,        -- letter, space, undo, pick, core, speak
    value       TEXT,                 -- the letter, the words a pick added, or what was spoken
    slot        INTEGER,              -- picks: position in the grid, 0 = top left
    phrase      INTEGER               -- picks: 1 if it was a whole phrase
);
CREATE INDEX IF NOT EXISTS events_by_message ON events(message_id);
"""

TAP_KINDS = ("letter", "space", "undo", "pick", "core")  # everything but speak


def now() -> str:
    """The current time, UTC, ISO 8601."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class UsageLog:
    """Writes messages to the SQLite file at path, and summarizes them.

    Opens a new connection for each write, so it is safe to call from the
    server's worker threads; SQLite serializes the writes.
    """

    def __init__(self, path: str | Path, mode: str | None = None, setup: str | None = None):
        """Create the tables if needed. With mode and setup, start a session for
        this server run; without them the log is for reading (summary) only."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = None
        with self._connect() as con:
            con.executescript(SCHEMA)
            if mode and setup:
                self.session_id = con.execute(
                    "INSERT INTO sessions (started_at, mode, setup) VALUES (?, ?, ?)",
                    (now(), mode, setup)).lastrowid

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A connection that commits on success, rolls back on error, and closes."""
        con = sqlite3.connect(self.path)
        try:
            con.execute("PRAGMA foreign_keys = ON")
            with con:
                yield con
        finally:
            con.close()

    def record(self, msg: LogRequest) -> int | None:
        """Save one message and its taps. Returns its id, or None if it had no taps.

        Taps and timing are worked out here from the events, not trusted from
        the page.
        """
        if self.session_id is None:
            raise RuntimeError("opened for reading: pass mode and setup to record")
        if not msg.events:
            return None
        words = units(msg.text)
        speaks = [e.ms for e in msg.events if e.kind == "speak"]
        row = (
            self.session_id,
            msg.started_at.isoformat(timespec="seconds"),
            msg.text,
            len(words),
            int(bool(speaks)),
            sum(e.kind in TAP_KINDS for e in msg.events),
            len(" ".join(words)),
            speaks[0] / 1000 if speaks else None,
            msg.slots,
        )
        with self._connect() as con:
            message_id = con.execute(
                "INSERT INTO messages (session_id, started_at, text, words, spoken, taps,"
                " baseline_taps, seconds, slots) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", row).lastrowid
            con.executemany(
                "INSERT INTO events (message_id, ms, kind, value, slot, phrase) VALUES (?, ?, ?, ?, ?, ?)",
                [(message_id, e.ms, e.kind, e.value or None, e.slot,
                  int(e.phrase) if e.kind == "pick" else None) for e in msg.events])
        return message_id

    def summary(self) -> UsageSummary:
        """Totals over every logged message: the real versions of the harness metrics.

        Savings and speed count spoken messages only; cleared ones are
        counted separately as abandoned.
        """
        with self._connect() as con:
            spoken, ksr, wpm, per_tap = con.execute("""
                SELECT COUNT(*),
                       1.0 - SUM(taps) * 1.0 / SUM(baseline_taps),
                       SUM(words) * 60.0 / SUM(seconds),
                       SUM(seconds) / SUM(taps)
                FROM messages
                WHERE spoken = 1
            """).fetchone()
            abandoned = con.execute("SELECT COUNT(*) FROM messages WHERE spoken = 0").fetchone()[0]
            taps_by_kind = dict(con.execute(
                "SELECT kind, COUNT(*) FROM events WHERE kind != 'speak' GROUP BY kind ORDER BY kind"))
            picks_by_slot = dict(con.execute(
                "SELECT slot, COUNT(*) FROM events WHERE kind = 'pick' GROUP BY slot ORDER BY slot"))
            runs = [f"{n} x {mode}, {setup}" for mode, setup, n in con.execute(
                "SELECT mode, setup, COUNT(*) FROM sessions GROUP BY mode, setup ORDER BY mode, setup")]

        def rounded(x, digits):
            return None if x is None else round(x, digits)

        return UsageSummary(
            spoken=spoken, abandoned=abandoned,
            ksr=rounded(ksr, 4), words_per_minute=rounded(wpm, 2),
            seconds_per_tap=rounded(per_tap, 2),
            taps_by_kind=taps_by_kind, picks_by_slot=picks_by_slot, runs=runs,
        )
