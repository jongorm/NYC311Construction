"""Build and compile the LangGraph state machine.

Graph structure:

    START -> scope_gate -> (in scope?) -> agent <-> tools
                                       -> refuse -> END
                            agent -> synthesize -> END
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from dob_chatbot.graph.nodes import (
    agent_node,
    refuse_node,
    scope_gate_node,
    synthesize_node,
)
from dob_chatbot.graph.routing import route_after_agent, route_after_scope
from dob_chatbot.graph.state import AgentState
from dob_chatbot.tools import ALL_TOOLS


def build_graph() -> StateGraph:
    """Construct and compile the agent graph with memory checkpointing."""

    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("scope_gate", scope_gate_node)
    graph.add_node("refuse", refuse_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_node("synthesize", synthesize_node)

    # Edges
    graph.add_edge(START, "scope_gate")

    graph.add_conditional_edges(
        "scope_gate",
        route_after_scope,
        {"agent": "agent", "refuse": "refuse"},
    )

    graph.add_edge("refuse", END)

    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "synthesize": "synthesize"},
    )

    # After tools, loop back to agent
    graph.add_edge("tools", "agent")

    graph.add_edge("synthesize", END)

    # Compile with memory checkpointer for multi-turn conversations
    checkpointer = MemorySaver()
    compiled = graph.compile(checkpointer=checkpointer)

    return compiled
