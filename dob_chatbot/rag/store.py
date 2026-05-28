"""ChromaDB vector store wrapper.

Provides a thin abstraction over ChromaDB so swapping to pgvector later
requires only changing this module.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import date

import chromadb

from dob_chatbot.config import get_settings
from dob_chatbot.models import RegulationExcerpt

logger = logging.getLogger(__name__)

COLLECTION_NAME = "dob_regulations"


def _get_embedding_function():
    """Build the embedding function based on config.

    Uses OpenAI embeddings when OPENAI_API_KEY is set and the model name
    starts with "text-embedding-". Falls back to Chroma's default
    embedding function (all-MiniLM-L6-v2) otherwise.
    """
    settings = get_settings()
    model = settings.embedding_model

    if model.startswith("text-embedding-") and settings.openai_api_key:
        from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

        return OpenAIEmbeddingFunction(
            api_key=settings.openai_api_key,
            model_name=model,
        )
    elif settings.openai_api_key == "" and model.startswith("text-embedding-"):
        # No OpenAI key — fall back to Chroma's default embedding
        logger.warning(
            "OPENAI_API_KEY not set; using Chroma default embeddings "
            "instead of %s",
            model,
        )
        return chromadb.utils.embedding_functions.DefaultEmbeddingFunction()
    else:
        # Explicit sentence-transformers model name
        from chromadb.utils.embedding_functions import (
            SentenceTransformerEmbeddingFunction,
        )

        return SentenceTransformerEmbeddingFunction(model_name=model)


def _make_client() -> chromadb.ClientAPI:
    settings = get_settings()
    return chromadb.PersistentClient(path=settings.chroma_dir)


def _get_collection(client: chromadb.ClientAPI):
    ef = _get_embedding_function()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )


def chunk_id(text: str, source_url: str) -> str:
    """Deterministic ID for a chunk so re-ingestion is idempotent."""
    h = hashlib.sha256(f"{source_url}::{text[:200]}".encode()).hexdigest()[:16]
    return h


class RegulationStore:
    """Thin wrapper around ChromaDB for regulation excerpts."""

    def __init__(self):
        self._client = _make_client()
        self._collection = _get_collection(self._client)

    @property
    def count(self) -> int:
        return self._collection.count()

    def add_chunks(self, chunks: list[dict]) -> int:
        """Add document chunks to the store. Skips duplicates (idempotent).

        Each chunk: {"text": str, "metadata": {source_url, document_title, section, retrieval_date}}
        Returns the number of chunks added.
        """
        if not chunks:
            return 0

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            cid = chunk_id(chunk["text"], chunk["metadata"]["source_url"])
            ids.append(cid)
            documents.append(chunk["text"])
            metadatas.append(chunk["metadata"])

        # Chroma's upsert handles duplicates
        self._collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

        logger.info("Upserted %d chunks into store", len(ids))
        return len(ids)

    def search(self, query: str, k: int = 5) -> list[RegulationExcerpt]:
        """Semantic search over the regulations corpus."""
        results = self._collection.query(
            query_texts=[query],
            n_results=k,
        )

        excerpts = []
        if results and results["documents"]:
            docs = results["documents"][0]
            metas = results["metadatas"][0] if results["metadatas"] else [{}] * len(docs)
            distances = results["distances"][0] if results["distances"] else [None] * len(docs)

            for doc, meta, dist in zip(docs, metas, distances):
                # Chroma returns L2 distances; convert to a 0-1 relevance score
                score = 1.0 / (1.0 + dist) if dist is not None else None
                excerpts.append(
                    RegulationExcerpt(
                        content=doc,
                        source_url=meta.get("source_url", ""),
                        document_title=meta.get("document_title", ""),
                        section=meta.get("section"),
                        retrieval_date=date.fromisoformat(
                            meta.get("retrieval_date", date.today().isoformat())
                        ),
                        relevance_score=score,
                    )
                )

        return excerpts

    def clear(self):
        """Delete the collection (for testing/re-ingestion)."""
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = _get_collection(self._client)
