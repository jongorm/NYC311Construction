"""Smoke tests for the full LangGraph pipeline.

These tests run end-to-end queries through the complete graph,
hitting live APIs (Anthropic, Socrata, GeoSearch). They validate
that the orchestration works: scope gating, tool calling, and
response synthesis.
"""

import uuid

import pytest

from langchain_core.messages import AIMessage, HumanMessage

from dob_chatbot.graph.build import build_graph


def _thread_id() -> dict:
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


@pytest.mark.live
class TestGraphSmoke:
    async def test_out_of_scope_refused(self):
        """An out-of-scope query should be refused politely."""
        graph = build_graph()
        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="What's the weather tomorrow?")],
                "is_in_scope": None,
                "scope_reason": None,
                "citations": [],
                "turn_count": 0,
            },
            config=_thread_id(),
        )

        assert result["is_in_scope"] is False

        # Last message should be the refusal
        last_msg = result["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        assert "construction" in last_msg.content.lower()

    async def test_permit_query(self):
        """A permit question should geocode then query permits."""
        graph = build_graph()
        result = await graph.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content="Is there active construction at 175 Greenwich Street, Manhattan?"
                    )
                ],
                "is_in_scope": None,
                "scope_reason": None,
                "citations": [],
                "turn_count": 0,
            },
            config=_thread_id(),
        )

        assert result["is_in_scope"] is True

        # The agent should have made tool calls (visible in message history)
        all_content = " ".join(
            m.content for m in result["messages"] if isinstance(m, AIMessage) and m.content
        )
        # Response should mention something about permits or the address
        assert any(
            kw in all_content.lower()
            for kw in ["permit", "bin", "175 greenwich", "as of", "construction"]
        )

    async def test_regulation_query(self):
        """A regulation question should search the vector store."""
        graph = build_graph()
        result = await graph.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content="How long does a sidewalk shed permit last?"
                    )
                ],
                "is_in_scope": None,
                "scope_reason": None,
                "citations": [],
                "turn_count": 0,
            },
            config=_thread_id(),
        )

        assert result["is_in_scope"] is True

        last_ai = None
        for m in reversed(result["messages"]):
            if isinstance(m, AIMessage) and m.content:
                last_ai = m
                break

        assert last_ai is not None
        # Should mention something about the duration
        content_lower = last_ai.content.lower()
        assert any(
            kw in content_lower
            for kw in ["one year", "1 year", "12 months", "year", "valid"]
        )
