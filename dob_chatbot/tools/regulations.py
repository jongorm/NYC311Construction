"""Vector retrieval over the regulations corpus."""

from __future__ import annotations

import logging

from dob_chatbot.models import RegulationExcerpt
from dob_chatbot.rag.store import RegulationStore

logger = logging.getLogger(__name__)


async def search_regulations(
    query: str,
    k: int = 5,
) -> list[RegulationExcerpt]:
    """Search the NYC construction regulations vector store.

    Args:
        query: Natural language search query.
        k: Number of results to return.

    Returns:
        List of relevant regulation excerpts with source metadata.
    """
    store = RegulationStore()
    results = store.search(query, k=k)
    logger.info(
        "Regulation search for %r returned %d results", query[:60], len(results)
    )
    return results
