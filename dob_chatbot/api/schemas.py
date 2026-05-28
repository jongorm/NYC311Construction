"""Request/response models for the API layer."""

from __future__ import annotations

from pydantic import BaseModel, Field

from dob_chatbot.models import Citation


class ChatRequest(BaseModel):
    thread_id: str = Field(description="Conversation thread ID for multi-turn.")
    message: str = Field(description="The user's message.")


class ChatResponse(BaseModel):
    response: str = Field(description="The chatbot's response text.")
    citations: list[Citation] = Field(default_factory=list)
    in_scope: bool = Field(description="Whether the query was in scope.")


class HealthResponse(BaseModel):
    status: str = "ok"
