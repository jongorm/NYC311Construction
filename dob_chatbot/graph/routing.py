"""Conditional edge routing functions for the state graph."""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage

from dob_chatbot.config import get_settings
from dob_chatbot.graph.state import AgentState

logger = logging.getLogger(__name__)


def route_after_scope(state: AgentState) -> str:
    """Route after the scope gate: refuse if out of scope, else agent."""
    if state.get("is_in_scope"):
        return "agent"
    return "refuse"


def route_after_agent(state: AgentState) -> str:
    """Route after the agent node.

    If the last message has tool_calls, go to tools.
    If max turns exceeded, go to synthesize.
    Otherwise, go to synthesize.
    """
    settings = get_settings()
    messages = state.get("messages", [])
    turn_count = state.get("turn_count", 0)

    # Check if max turns exceeded
    if turn_count >= settings.max_turns:
        logger.warning("Max turns (%d) reached, forcing synthesis", settings.max_turns)
        return "synthesize"

    # Check if the last message has tool calls
    if messages:
        last = messages[-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"

    return "synthesize"
