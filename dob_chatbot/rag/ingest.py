"""Build the vector store from regulation sources.

Orchestrates: load sources -> chunk text -> embed and store in ChromaDB.
Re-runs are idempotent (chunks are upserted by content hash).
"""

from __future__ import annotations

import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from dob_chatbot.rag.loaders import load_all_sources
from dob_chatbot.rag.store import RegulationStore

logger = logging.getLogger(__name__)

# ~800 tokens ≈ ~3200 chars (4 chars/token average)
CHUNK_SIZE = 3200
CHUNK_OVERLAP = 400


def _chunk_documents(docs: list[dict]) -> list[dict]:
    """Split raw documents into smaller chunks, preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict] = []
    for doc in docs:
        texts = splitter.split_text(doc["text"])
        for i, text in enumerate(texts):
            chunk_meta = dict(doc["metadata"])
            if len(texts) > 1:
                # Append chunk index to section for traceability
                section = chunk_meta.get("section") or ""
                chunk_meta["section"] = f"{section} (chunk {i + 1}/{len(texts)})".strip()
            chunks.append({"text": text, "metadata": chunk_meta})

    return chunks


async def run_ingestion() -> dict:
    """Run the full ingestion pipeline.

    Returns a summary dict with counts.
    """
    logger.info("Starting RAG ingestion pipeline")

    # 1. Load all sources
    raw_docs = await load_all_sources()
    logger.info("Loaded %d raw documents", len(raw_docs))

    if not raw_docs:
        logger.warning("No documents loaded — check source URLs and network")
        return {"raw_documents": 0, "chunks": 0, "stored": 0}

    # 2. Chunk
    chunks = _chunk_documents(raw_docs)
    logger.info("Chunked into %d pieces", len(chunks))

    # 3. Store (upsert = idempotent)
    store = RegulationStore()
    stored = store.add_chunks(chunks)

    summary = {
        "raw_documents": len(raw_docs),
        "chunks": len(chunks),
        "stored": stored,
        "total_in_store": store.count,
    }
    logger.info("Ingestion complete: %s", summary)
    return summary
