"""Graph node implementations: scope gate, agent, synthesizer, refusal."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from dob_chatbot.config import get_settings
from dob_chatbot.graph.state import AgentState
from dob_chatbot.tools import ALL_TOOLS

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _load_prompt(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text()


# ---------------------------------------------------------------------------
# Scope gate
# ---------------------------------------------------------------------------


async def scope_gate_node(state: AgentState) -> dict:
    """Cheap classifier that decides if the user's question is in scope.

    Uses a small model (Haiku) with ~50 tokens of output.
    Returns strict JSON: {"in_scope": bool, "reason": str}.
    """
    settings = get_settings()
    gate_llm = ChatAnthropic(
        model=settings.gate_model,
        api_key=settings.anthropic_api_key,
        max_tokens=100,
        temperature=0.0,
    )

    system_prompt = _load_prompt("scope_gate.txt")

    # Get the latest user message
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    if not user_messages:
        return {"is_in_scope": False, "scope_reason": "No user message found."}

    latest_msg = user_messages[-1]

    response = await gate_llm.ainvoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=latest_msg.content),
    ])

    # Parse the JSON response
    try:
        result = json.loads(response.content)
        in_scope = result.get("in_scope", False)
        reason = result.get("reason", "")
    except (json.JSONDecodeError, AttributeError):
        # When in doubt, refuse — false-positive refusals are recoverable
        logger.warning("Scope gate returned unparseable response: %s", response.content)
        in_scope = False
        reason = "Could not determine scope."

    logger.info("Scope gate: in_scope=%s reason=%s", in_scope, reason)
    return {"is_in_scope": in_scope, "scope_reason": reason}


# ---------------------------------------------------------------------------
# Refusal
# ---------------------------------------------------------------------------


async def refuse_node(state: AgentState) -> dict:
    """Return a polite out-of-scope message."""
    reason = state.get("scope_reason", "")

    message = (
        "I'm sorry, but that question is outside what I can help with. "
        "I'm specifically designed to answer questions about **NYC construction projects "
        "and construction-site compliance**, including:\n\n"
        "- Active construction permits at a specific address\n"
        "- How long construction has been going on\n"
        "- Whether after-hours work is authorized\n"
        "- Sidewalk sheds, scaffolding, and dumpsters\n"
        "- Complaints and violations at a construction site\n"
        "- NYC construction codes and regulations\n"
        "- Which agency to report construction issues to\n\n"
        "If you have a question about construction in NYC, feel free to ask!"
    )

    return {"messages": [AIMessage(content=message)]}


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


async def agent_node(state: AgentState) -> dict:
    """Main agent node — calls the LLM with tools bound."""
    settings = get_settings()
    agent_llm = ChatAnthropic(
        model=settings.agent_model,
        api_key=settings.anthropic_api_key,
        max_tokens=4096,
        temperature=0.0,
    )

    agent_with_tools = agent_llm.bind_tools(ALL_TOOLS)

    system_prompt = _load_prompt("agent_system.txt")

    # Build message list: system prompt + conversation history
    messages = [SystemMessage(content=system_prompt)] + list(state["messages"])

    response = await agent_with_tools.ainvoke(messages)

    turn_count = state.get("turn_count", 0) + 1
    return {"messages": [response], "turn_count": turn_count}


# ---------------------------------------------------------------------------
# Synthesizer
# ---------------------------------------------------------------------------


async def synthesize_node(state: AgentState) -> dict:
    """Final formatting pass ensuring citations and proper formatting.

    Rather than making another LLM call (which adds latency and cost),
    this node does light post-processing on the agent's final response.
    A full LLM synthesis pass can be enabled for production if needed.
    """
    messages = state.get("messages", [])
    citations = state.get("citations", [])

    # Find the last AI message (the agent's final answer)
    last_ai = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            last_ai = msg
            break

    if last_ai is None:
        return {}

    content = last_ai.content

    # Append "as of" timestamp if not already present
    from datetime import date

    today = date.today().isoformat()
    if "as of" not in content.lower():
        content += f"\n\n*Data retrieved as of {today}. NYC DOB data updates daily and may lag.*"

    # Replace the last AI message with the cleaned version
    return {"messages": [AIMessage(content=content)]}
