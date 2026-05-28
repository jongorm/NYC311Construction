"""FastAPI application for the DOB chatbot."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, HumanMessage

from dob_chatbot.api.schemas import ChatRequest, ChatResponse, HealthResponse
from dob_chatbot.graph.build import build_graph

logger = logging.getLogger(__name__)

app = FastAPI(
    title="NYC DOB Construction Compliance Chatbot",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Build the graph once at startup
_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse()


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    graph = _get_graph()

    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content=req.message)],
            "is_in_scope": None,
            "scope_reason": None,
            "citations": [],
            "turn_count": 0,
        },
        config={"configurable": {"thread_id": req.thread_id}},
    )

    # Extract the final AI response
    response_text = ""
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            response_text = msg.content
            break

    in_scope = result.get("is_in_scope", True)
    citations = result.get("citations", [])

    return ChatResponse(
        response=response_text,
        citations=citations,
        in_scope=in_scope,
    )
