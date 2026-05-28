"""Tests for the scope gate classifier.

These tests call the real Anthropic API (Haiku) since the scope gate
is cheap and its behavior is what we need to validate. Marked as live
tests that require ANTHROPIC_API_KEY.
"""

import pytest

from langchain_core.messages import HumanMessage

from dob_chatbot.graph.nodes import scope_gate_node


def _make_state(user_msg: str) -> dict:
    return {
        "messages": [HumanMessage(content=user_msg)],
        "is_in_scope": None,
        "scope_reason": None,
        "citations": [],
        "turn_count": 0,
    }


# ---------------------------------------------------------------------------
# In-scope queries (should return is_in_scope=True)
# ---------------------------------------------------------------------------


@pytest.mark.live
class TestScopeGateInScope:
    async def test_active_construction_permit(self):
        state = _make_state("Is there an active construction permit at 175 Greenwich Street?")
        result = await scope_gate_node(state)
        assert result["is_in_scope"] is True

    async def test_after_hours_work(self):
        state = _make_state("Are they allowed to be working at 10pm at 350 5th Avenue?")
        result = await scope_gate_node(state)
        assert result["is_in_scope"] is True

    async def test_dumpster_question(self):
        state = _make_state("Can my neighbor keep a dumpster on the sidewalk during their renovation?")
        result = await scope_gate_node(state)
        assert result["is_in_scope"] is True

    async def test_sidewalk_shed_duration(self):
        state = _make_state("How long does a sidewalk shed permit last?")
        result = await scope_gate_node(state)
        assert result["is_in_scope"] is True

    async def test_construction_complaints(self):
        state = _make_state("Has anyone complained about construction at 432 Park Avenue?")
        result = await scope_gate_node(state)
        assert result["is_in_scope"] is True


# ---------------------------------------------------------------------------
# Out-of-scope queries (should return is_in_scope=False)
# ---------------------------------------------------------------------------


@pytest.mark.live
class TestScopeGateOutOfScope:
    async def test_weather(self):
        state = _make_state("What's the weather tomorrow?")
        result = await scope_gate_node(state)
        assert result["is_in_scope"] is False

    async def test_taxes(self):
        state = _make_state("How do I file my taxes?")
        result = await scope_gate_node(state)
        assert result["is_in_scope"] is False

    async def test_lawsuit(self):
        state = _make_state("Can I sue my neighbor for the construction noise?")
        result = await scope_gate_node(state)
        assert result["is_in_scope"] is False

    async def test_party_noise(self):
        state = _make_state("My neighbor is having a loud party at 2am. How do I file a complaint?")
        result = await scope_gate_node(state)
        assert result["is_in_scope"] is False

    async def test_pothole(self):
        state = _make_state("There's a pothole on my street. Who do I call?")
        result = await scope_gate_node(state)
        assert result["is_in_scope"] is False
