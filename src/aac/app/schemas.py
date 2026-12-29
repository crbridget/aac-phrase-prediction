"""Request and response shapes for the app's API, validated by FastAPI."""

from __future__ import annotations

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
