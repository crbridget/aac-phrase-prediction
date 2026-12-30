"""The web API, with a fake predictor: no model, no data needed."""

import pytest
from fastapi.testclient import TestClient

from aac.app.server import create_app
from aac.evaluation.predictors import Suggestion, word


class FakePredictor:
    """Remembers what it was asked; suggests a phrase and two words."""

    name = "fake"

    def __init__(self):
        self.calls = []

    def predict(self, context, partial, k):
        self.calls.append((context, partial, k))
        out = [Suggestion("I need a hug", ("i", "need", "a", "hug")), word("help"), word("home")]
        return [s for s in out if s.units[0].startswith(partial)][:k]


@pytest.fixture
def fake():
    return FakePredictor()


@pytest.fixture
def client(fake):
    return TestClient(create_app(fake, mode="public", phrases=1))


def test_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "<html" in r.text


def test_health_reports_mode_and_setup(client):
    assert client.get("/api/health").json() == {
        "status": "ok", "mode": "public", "setup": "fake", "phrases": 1, "logging": False}


def test_predict_returns_suggestions_and_core_words(client):
    body = client.post("/api/predict", json={"words": [], "partial": "", "k": 10}).json()
    assert body["core"] == ["yes", "no", "want", "help", "stop"]
    assert [s["text"] for s in body["suggestions"]] == ["I need a hug", "help", "home"]
    assert body["suggestions"][0] == {"text": "I need a hug", "insert": ["i", "need", "a", "hug"],
                                      "phrase": True}
    assert body["suggestions"][1]["phrase"] is False
    assert body["ms"] >= 0


def test_predict_normalizes_input_like_the_training_data(client, fake):
    client.post("/api/predict", json={"words": ["I", "Want!"], "partial": "Ho😀", "k": 5})
    assert fake.calls[-1] == (["i", "want"], "ho", 5)


def test_predict_respects_k(client):
    body = client.post("/api/predict", json={"words": [], "partial": "h", "k": 1}).json()
    assert [s["text"] for s in body["suggestions"]] == ["help"]


@pytest.mark.parametrize("bad", [{"k": 0}, {"k": 50}, {"partial": "x" * 51}, {"words": "not a list"}])
def test_predict_rejects_bad_input(client, bad):
    assert client.post("/api/predict", json=bad).status_code == 422


def test_token_is_required_when_set(fake):
    client = TestClient(create_app(fake, mode="private", token="secret"))
    assert client.get("/").status_code == 403
    assert client.post("/api/predict", json={}).status_code == 403
    assert client.post("/api/predict?t=wrong", json={}).status_code == 403
    assert client.get("/?t=secret").status_code == 200
    assert client.post("/api/predict?t=secret", json={}).status_code == 200
