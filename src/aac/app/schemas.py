"""Request and response shapes for the app's API, validated by FastAPI."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """What she has typed so far."""

    words: list[str] = Field(default_factory=list, max_length=100,
                             description="finished words of the message so far")
    partial: str = Field("", max_length=50, description="letters typed of the current word")
    k: int = Field(10, ge=1, le=12, description="how many suggestions to show")


class SuggestionOut(BaseModel):
    text: str = Field(description="what the button shows")
    insert: list[str] = Field(description="words picking it adds, from the current word on")
    phrase: bool = Field(description="a whole phrase from her phrase bank, not one word")


class PredictResponse(BaseModel):
    core: list[str] = Field(description="core words, always shown in the same place")
    suggestions: list[SuggestionOut]
    ms: float = Field(description="time the predictor took, in milliseconds")


class Health(BaseModel):
    status: str
    mode: str = Field(description="private (her messages) or public (no private data)")
    setup: str = Field(description="the prediction setup's name")
    phrases: int = Field(description="phrases in the phrase bank")
    logging: bool = Field(False, description="whether usage is saved to the local log (--log)")


class Event(BaseModel):
    """One tap while writing a message."""

    kind: Literal["letter", "space", "undo", "pick", "core", "speak"]
    ms: int = Field(ge=0, description="milliseconds since the message's first tap")
    value: str = Field("", max_length=500, description="the letter, the words added, or what was spoken")
    slot: int | None = Field(None, ge=0, le=11, description="picks: position in the grid, 0 = top left")
    phrase: bool = Field(False, description="picks: a whole phrase")


class LogRequest(BaseModel):
    """One finished message, sent when she clears it or leaves the page."""

    started_at: datetime = Field(description="when she made the first tap")
    text: str = Field(max_length=500, description="what she said, or had typed if never spoken")
    slots: int = Field(ge=1, le=12, description="suggestions on screen")
    events: list[Event] = Field(max_length=2000)


class UsageSummary(BaseModel):
    """The real versions of the harness metrics, over every logged message."""

    spoken: int = Field(description="messages she spoke")
    abandoned: int = Field(description="messages cleared without speaking")
    ksr: float | None = Field(description="keystroke savings over spoken messages")
    words_per_minute: float | None
    seconds_per_tap: float | None = Field(description="her real pace; the harness assumes 1.5")
    taps_by_kind: dict[str, int]
    picks_by_slot: dict[int, int] = Field(description="how often each grid position was picked")
    runs: list[str] = Field(description="server runs: how many, in which mode, with which setup")
