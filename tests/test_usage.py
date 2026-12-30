"""The usage log: SQLite writes, the summary's numbers, and the /api/log routes."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from aac.app.schemas import LogRequest
from aac.app.server import create_app
from aac.app.usage import UsageLog
from test_app import FakePredictor

# "I need help": typing every letter and space takes 11 taps. She types "i",
# picks the phrase "need" from slot 2, uses the core word "help", and speaks.
MESSAGE = {
    "started_at": "2026-12-30T10:00:00Z",
    "text": "I need help",
    "slots": 5,
    "events": [
        {"kind": "letter", "ms": 0, "value": "i"},
        {"kind": "space", "ms": 1500},
        {"kind": "pick", "ms": 3000, "value": "need", "slot": 2},
        {"kind": "core", "ms": 4500, "value": "help"},
        {"kind": "speak", "ms": 6000, "value": "I need help"},
    ],
}


@pytest.fixture
def log(tmp_path):
    return UsageLog(tmp_path / "usage.db", mode="public", setup="fake")


def rows(log, sql):
    with sqlite3.connect(log.path) as con:
        return con.execute(sql).fetchall()


def test_record_saves_the_message_and_its_events(log):
    message_id = log.record(LogRequest(**MESSAGE))
    assert rows(log, "SELECT text, words, spoken, taps, baseline_taps, seconds, slots FROM messages") == [
        ("I need help", 3, 1, 4, 11, 6.0, 5)]
    assert rows(log, "SELECT kind, value, slot, phrase FROM events ORDER BY id") == [
        ("letter", "i", None, None), ("space", None, None, None), ("pick", "need", 2, 0),
        ("core", "help", None, None), ("speak", "I need help", None, None)]
    assert rows(log, "SELECT DISTINCT message_id FROM events") == [(message_id,)]


def test_summary_gives_real_savings_and_speed(log):
    log.record(LogRequest(**MESSAGE))
    s = log.summary()
    assert s.spoken == 1 and s.abandoned == 0
    assert s.ksr == round(1 - 4 / 11, 4)
    assert s.words_per_minute == 30.0       # 3 words in 6 seconds
    assert s.seconds_per_tap == 1.5         # 6 seconds over 4 taps
    assert s.taps_by_kind == {"core": 1, "letter": 1, "pick": 1, "space": 1}
    assert s.picks_by_slot == {2: 1}
    assert s.runs == ["1 x public, fake"]


def test_cleared_messages_count_as_abandoned_not_in_savings(log):
    unspoken = {**MESSAGE, "events": MESSAGE["events"][:-1]}
    log.record(LogRequest(**unspoken))
    s = log.summary()
    assert (s.spoken, s.abandoned, s.ksr) == (0, 1, None)


def test_empty_message_is_not_saved(log):
    assert log.record(LogRequest(**{**MESSAGE, "events": []})) is None
    assert rows(log, "SELECT COUNT(*) FROM messages") == [(0,)]


def test_read_only_log_starts_no_session_and_cannot_record(log):
    reader = UsageLog(log.path)
    assert rows(log, "SELECT COUNT(*) FROM sessions") == [(1,)]
    with pytest.raises(RuntimeError):
        reader.record(LogRequest(**MESSAGE))


def test_api_logs_and_summarizes(log):
    client = TestClient(create_app(FakePredictor(), mode="public", usage=log))
    assert client.get("/api/health").json()["logging"] is True
    assert client.post("/api/log", json=MESSAGE).status_code == 201
    assert client.get("/api/usage").json()["spoken"] == 1


def test_api_log_is_off_by_default():
    client = TestClient(create_app(FakePredictor(), mode="public"))
    assert client.post("/api/log", json=MESSAGE).status_code == 404
    assert client.get("/api/usage").status_code == 404


@pytest.mark.parametrize("bad", [{"kind": "explode", "ms": 0}, {"kind": "letter", "ms": -1},
                                 {"kind": "pick", "ms": 0, "slot": 99}])
def test_api_log_rejects_bad_events(log, bad):
    client = TestClient(create_app(FakePredictor(), mode="public", usage=log))
    assert client.post("/api/log", json={**MESSAGE, "events": [bad]}).status_code == 422
