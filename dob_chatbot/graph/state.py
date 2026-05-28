"""Agent state definition for the LangGraph state machine."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from dob_chatbot.models import Citation


class AgentState(TypedDict):
    """State carried through the LangGraph state machine.

    messages:     Conversation history (auto-appended via add_messages reducer).
    is_in_scope:  Result of the scope gate classifier.
    scope_reason: Short explanation from the scope gate.
    citations:    Accumulated citations from tool calls.
    turn_count:   Number of agent->tool loops so far.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    is_in_scope: bool | None
    scope_reason: str | None
    citations: list[Citation]
    turn_count: int
