"""
Index node for the Sales Research Agent LangGraph pipeline.

Splits crawled Markdown pages into chunks and upserts them into the
session's Qdrant collection via ``VectorStoreManager``.

Requirements: 7.1, 7.4
"""

from __future__ import annotations

import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent.models import AgentState, CrawledPage
from agent.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

# Chunk size and overlap expressed in characters as a proxy for tokens.
# 512 tokens * 4 chars/token ≈ 2048 chars; 50 tokens * 4 chars/token = 200 chars.
_CHUNK_SIZE = 512 * 4   # 2048 characters
_CHUNK_OVERLAP = 50 * 4  # 200 characters

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=_CHUNK_SIZE,
    chunk_overlap=_CHUNK_OVERLAP,
)


async def index_node(state: AgentState) -> dict:
    """Execute the indexing step of the research pipeline.

    Splits each crawled page's ``content_markdown`` into overlapping chunks
    and upserts them into the session's Qdrant collection.  If Qdrant
    initialisation or upsert fails, ``vector_store`` is set to ``None`` and
    a warning is logged.

    Parameters
    ----------
    state:
        The current ``AgentState``.

    Returns
    -------
    dict
        Partial state update with key:
        - ``vector_store`` — a ``VectorStoreManager`` instance on success,
          or ``None`` on failure.
    """
    pages: list[CrawledPage] = state.crawled_pages

    if not pages:
        logger.info("index_node: no crawled pages to index.")
        return {"vector_store": None}

    # Collect all text chunks from all pages.
    all_chunks: list[str] = []
    for page in pages:
        if not page.content_markdown:
            continue
        chunks = _splitter.split_text(page.content_markdown)
        all_chunks.extend(chunks)

    if not all_chunks:
        logger.info("index_node: all crawled pages had empty content — nothing to index.")
        return {"vector_store": None}

    # Initialise the vector store for this session.
    try:
        vsm = VectorStoreManager(session_id=state.session_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "index_node: VectorStoreManager init failed for session '%s': %s — "
            "setting vector_store to None.",
            state.session_id,
            exc,
        )
        return {"vector_store": None}

    if not vsm._available:  # noqa: SLF001  (internal flag, checked for fallback)
        logger.warning(
            "index_node: Qdrant unavailable for session '%s' — setting vector_store to None.",
            state.session_id,
        )
        return {"vector_store": None}

    # Upsert chunks into the collection.
    try:
        await vsm.add_documents(all_chunks)
        logger.info(
            "index_node: indexed %d chunk(s) for session '%s'.",
            len(all_chunks),
            state.session_id,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "index_node: add_documents failed for session '%s': %s — "
            "setting vector_store to None.",
            state.session_id,
            exc,
        )
        return {"vector_store": None}

    return {"vector_store": vsm}
