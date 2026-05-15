"""
Vector Store Manager for the Sales Research Agent.

Creates and destroys per-session in-memory Qdrant collections.
Uses FastEmbed (sentence-transformers/all-MiniLM-L6-v2) for embeddings.

Each VectorStoreManager instance is scoped to one session_id and uses a
unique collection name derived from it.  Collections from other sessions
are never accessible through this instance.

Requirements: 7.1, 7.2, 7.3, 7.4
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Embedding vector size for sentence-transformers/all-MiniLM-L6-v2
_VECTOR_SIZE = 384
_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _sanitise_session_id(session_id: str) -> str:
    """Return a collection name that is safe for Qdrant (alphanumeric + underscore)."""
    sanitised = re.sub(r"[^a-zA-Z0-9_]", "_", session_id)
    return f"session_{sanitised}"


class VectorStoreManager:
    """
    Manages a single in-memory Qdrant collection scoped to one research session.

    Usage::

        vsm = VectorStoreManager(session_id="abc123")
        await vsm.add_documents(["chunk one", "chunk two"])
        results = await vsm.similarity_search("some query", k=3)
        vsm.destroy()

    If Qdrant initialisation fails the instance silently degrades:
    ``add_documents`` becomes a no-op and ``similarity_search`` returns an
    empty list, satisfying Requirement 7.4.
    """

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self._collection_name = _sanitise_session_id(session_id)
        self._client = None  # qdrant_client.QdrantClient | None
        self._embed_model = None  # fastembed.TextEmbedding | None
        self._available = False

        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
            from fastembed import TextEmbedding

            self._client = QdrantClient(":memory:")
            self._embed_model = TextEmbedding(model_name=_EMBED_MODEL)

            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(size=_VECTOR_SIZE, distance=Distance.COSINE),
            )
            self._available = True
            logger.debug(
                "VectorStoreManager: created collection '%s' for session '%s'",
                self._collection_name,
                self._session_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "VectorStoreManager: Qdrant initialisation failed for session '%s' — "
                "vector store will be unavailable; falling back to raw text. Error: %s",
                self._session_id,
                exc,
            )
            self._available = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def add_documents(self, chunks: list[str]) -> None:
        """Embed and upsert text chunks into the session collection.

        Parameters
        ----------
        chunks:
            Plain-text strings to index.  An empty list is a no-op.

        Requirements: 7.1
        """
        if not self._available or not chunks:
            return

        try:
            from qdrant_client.models import PointStruct

            # Generate embeddings (fastembed returns a generator of numpy arrays)
            embeddings = list(self._embed_model.embed(chunks))

            points = [
                PointStruct(
                    id=i,
                    vector=embedding.tolist(),
                    payload={"text": chunk},
                )
                for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
            ]

            self._client.upsert(
                collection_name=self._collection_name,
                points=points,
            )
            logger.debug(
                "VectorStoreManager: upserted %d chunks into collection '%s'",
                len(points),
                self._collection_name,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "VectorStoreManager: add_documents failed for session '%s': %s",
                self._session_id,
                exc,
            )

    async def similarity_search(self, query: str, k: int = 5) -> list[str]:
        """Return the top-k most semantically relevant chunks for *query*.

        Parameters
        ----------
        query:
            The search query string.
        k:
            Number of results to return.

        Returns
        -------
        list[str]
            Ordered list of text chunks (most relevant first).
            Returns an empty list when the vector store is unavailable or
            the collection is empty.

        Requirements: 7.2
        """
        if not self._available:
            return []

        try:
            # Embed the query
            query_embedding = list(self._embed_model.embed([query]))[0].tolist()

            results = self._client.query_points(
                collection_name=self._collection_name,
                query=query_embedding,
                limit=k,
            )
            return [hit.payload["text"] for hit in results.points]
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "VectorStoreManager: similarity_search failed for session '%s': %s",
                self._session_id,
                exc,
            )
            return []

    def destroy(self) -> None:
        """Delete the session collection and release resources.

        Safe to call even when the vector store is unavailable.

        Requirements: 7.3
        """
        if not self._available or self._client is None:
            return

        try:
            self._client.delete_collection(collection_name=self._collection_name)
            logger.debug(
                "VectorStoreManager: destroyed collection '%s' for session '%s'",
                self._collection_name,
                self._session_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "VectorStoreManager: destroy failed for session '%s': %s",
                self._session_id,
                exc,
            )
        finally:
            self._available = False
            self._client = None
            self._embed_model = None
