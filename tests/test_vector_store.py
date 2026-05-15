"""
Unit tests for agent/vector_store.py — VectorStoreManager.

Tests cover:
- Successful initialisation and collection creation
- add_documents indexes chunks and similarity_search retrieves them
- destroy cleans up the collection
- Graceful degradation when Qdrant is unavailable (vector_store = None path)
- Session isolation via unique collection names
- Edge cases: empty chunks, k > number of indexed docs

Requirements: 7.1, 7.2, 7.3, 7.4
"""

from __future__ import annotations

import pytest
from unittest.mock import patch, MagicMock

from agent.vector_store import VectorStoreManager, _sanitise_session_id


# ---------------------------------------------------------------------------
# Helper / utility tests
# ---------------------------------------------------------------------------


def test_sanitise_session_id_alphanumeric():
    assert _sanitise_session_id("abc123") == "session_abc123"


def test_sanitise_session_id_replaces_special_chars():
    result = _sanitise_session_id("session-id/with:special chars!")
    assert result.startswith("session_")
    # No hyphens, slashes, colons, spaces, or exclamation marks
    assert "-" not in result
    assert "/" not in result
    assert ":" not in result
    assert " " not in result
    assert "!" not in result


def test_sanitise_session_id_unique_per_session():
    """Different session IDs must produce different collection names."""
    assert _sanitise_session_id("session_a") != _sanitise_session_id("session_b")


# ---------------------------------------------------------------------------
# Initialisation tests
# ---------------------------------------------------------------------------


def test_init_success():
    """VectorStoreManager should initialise successfully when Qdrant is available."""
    vsm = VectorStoreManager(session_id="test_init_success")
    assert vsm._available is True
    assert vsm._client is not None
    assert vsm._embed_model is not None
    vsm.destroy()


def test_init_failure_sets_unavailable(caplog):
    """When Qdrant init raises, _available must be False and a warning logged."""
    import logging

    with patch("agent.vector_store.VectorStoreManager.__init__") as mock_init:
        # Simulate the failure path by directly testing the fallback state
        pass

    # Test the real failure path by patching QdrantClient to raise
    with patch("qdrant_client.QdrantClient", side_effect=RuntimeError("qdrant down")):
        with caplog.at_level(logging.WARNING, logger="agent.vector_store"):
            vsm = VectorStoreManager(session_id="fail_session")

    assert vsm._available is False
    assert vsm._client is None
    assert "unavailable" in caplog.text.lower() or "failed" in caplog.text.lower()


def test_collection_name_derived_from_session_id():
    vsm = VectorStoreManager(session_id="my_session_42")
    assert "my_session_42" in vsm._collection_name
    vsm.destroy()


# ---------------------------------------------------------------------------
# add_documents tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_documents_indexes_chunks():
    """add_documents should not raise and should make chunks searchable."""
    vsm = VectorStoreManager(session_id="test_add_docs")
    chunks = ["The sky is blue.", "Python is a programming language."]
    await vsm.add_documents(chunks)
    # Verify the collection has points
    count = vsm._client.count(collection_name=vsm._collection_name)
    assert count.count == len(chunks)
    vsm.destroy()


@pytest.mark.asyncio
async def test_add_documents_empty_list_is_noop():
    """Passing an empty list to add_documents should not raise or add any points."""
    vsm = VectorStoreManager(session_id="test_add_empty")
    await vsm.add_documents([])
    count = vsm._client.count(collection_name=vsm._collection_name)
    assert count.count == 0
    vsm.destroy()


@pytest.mark.asyncio
async def test_add_documents_noop_when_unavailable():
    """add_documents should silently do nothing when vector store is unavailable."""
    vsm = VectorStoreManager(session_id="test_add_unavailable")
    vsm._available = False  # force unavailable
    # Should not raise
    await vsm.add_documents(["some text"])


# ---------------------------------------------------------------------------
# similarity_search tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_similarity_search_returns_relevant_chunks():
    """similarity_search should return the most relevant indexed chunks."""
    vsm = VectorStoreManager(session_id="test_search")
    chunks = [
        "Machine learning is a subset of artificial intelligence.",
        "The Eiffel Tower is located in Paris, France.",
        "Python is widely used for data science and ML.",
    ]
    await vsm.add_documents(chunks)

    results = await vsm.similarity_search("artificial intelligence and machine learning", k=2)
    assert len(results) <= 2
    assert len(results) >= 1
    # The ML-related chunks should rank higher than the Eiffel Tower chunk
    assert any("machine learning" in r.lower() or "python" in r.lower() for r in results)
    vsm.destroy()


@pytest.mark.asyncio
async def test_similarity_search_returns_empty_when_unavailable():
    """similarity_search must return [] when vector store is unavailable (Req 7.4)."""
    vsm = VectorStoreManager(session_id="test_search_unavailable")
    vsm._available = False
    results = await vsm.similarity_search("anything")
    assert results == []


@pytest.mark.asyncio
async def test_similarity_search_k_limits_results():
    """similarity_search should return at most k results."""
    vsm = VectorStoreManager(session_id="test_search_k")
    chunks = [f"Document number {i} with some content." for i in range(10)]
    await vsm.add_documents(chunks)

    results = await vsm.similarity_search("document content", k=3)
    assert len(results) <= 3
    vsm.destroy()


@pytest.mark.asyncio
async def test_similarity_search_k_larger_than_indexed():
    """When k > number of indexed docs, return all available docs without error."""
    vsm = VectorStoreManager(session_id="test_search_k_large")
    chunks = ["Only one document here."]
    await vsm.add_documents(chunks)

    results = await vsm.similarity_search("document", k=10)
    assert len(results) == 1
    vsm.destroy()


@pytest.mark.asyncio
async def test_similarity_search_empty_collection():
    """similarity_search on an empty collection should return []."""
    vsm = VectorStoreManager(session_id="test_search_empty")
    results = await vsm.similarity_search("query on empty store", k=5)
    assert results == []
    vsm.destroy()


# ---------------------------------------------------------------------------
# destroy tests
# ---------------------------------------------------------------------------


def test_destroy_cleans_up():
    """destroy() should delete the collection and set _available to False."""
    vsm = VectorStoreManager(session_id="test_destroy")
    assert vsm._available is True
    vsm.destroy()
    assert vsm._available is False
    assert vsm._client is None
    assert vsm._embed_model is None


def test_destroy_safe_when_unavailable():
    """destroy() must not raise when the vector store was never initialised."""
    vsm = VectorStoreManager(session_id="test_destroy_unavailable")
    vsm._available = False
    vsm._client = None
    # Should not raise
    vsm.destroy()


def test_destroy_idempotent():
    """Calling destroy() twice should not raise."""
    vsm = VectorStoreManager(session_id="test_destroy_twice")
    vsm.destroy()
    vsm.destroy()  # second call — must be safe


# ---------------------------------------------------------------------------
# Session isolation tests (Req 7.3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sessions_are_isolated():
    """Two VectorStoreManager instances must not share data (Req 7.3)."""
    vsm_a = VectorStoreManager(session_id="session_a_isolation")
    vsm_b = VectorStoreManager(session_id="session_b_isolation")

    await vsm_a.add_documents(["Secret data for session A only."])

    # Session B should not find session A's data
    results_b = await vsm_b.similarity_search("Secret data session A", k=5)
    assert results_b == []

    vsm_a.destroy()
    vsm_b.destroy()


def test_unique_collection_names_per_session():
    """Each session must use a distinct collection name (Req 7.3)."""
    vsm_a = VectorStoreManager(session_id="unique_a")
    vsm_b = VectorStoreManager(session_id="unique_b")
    assert vsm_a._collection_name != vsm_b._collection_name
    vsm_a.destroy()
    vsm_b.destroy()
