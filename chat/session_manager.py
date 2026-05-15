"""
Session manager for the Sales Research Agent chat interface.

Manages active ``ResearchSession`` objects keyed by ``session_id``.
Creates a new session when a new company query arrives and reuses the
existing session for follow-up questions within the same chat session.

Requirements: 6.1, 6.4, 7.3
"""

from __future__ import annotations

import logging
import time
from typing import Dict, Optional

from agent.models import AgentState, ResearchSession

logger = logging.getLogger(__name__)


class SessionManager:
    """Manages active ResearchSession objects keyed by session_id.

    Each Chainlit user session maps to one ``session_id``.  Within that
    session the manager tracks the current ``ResearchSession`` so that
    follow-up questions can reuse the already-collected state rather than
    triggering a full new research run.

    Requirements: 6.1, 6.4, 7.3
    """

    def __init__(self) -> None:
        # Maps session_id → ResearchSession
        self._sessions: Dict[str, ResearchSession] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_session(self, session_id: str) -> Optional[ResearchSession]:
        """Return the active ResearchSession for *session_id*, or None."""
        return self._sessions.get(session_id)

    def create_session(
        self,
        session_id: str,
        query: str,
        company_name: Optional[str] = None,
        company_url: Optional[str] = None,
    ) -> ResearchSession:
        """Create a brand-new ResearchSession for *session_id*.

        Any previously stored session for this *session_id* is discarded so
        that the new research run starts with a clean ``AgentState``
        (Requirement 6.4 — new company query triggers a fresh session).

        Parameters
        ----------
        session_id:
            Unique identifier for the chat session (provided by Chainlit).
        query:
            The raw user query that triggered this new session.
        company_name:
            Optional pre-extracted company name.
        company_url:
            Optional pre-extracted company URL.

        Returns
        -------
        ResearchSession
            The newly created session.
        """
        initial_state = AgentState(query=query, session_id=session_id)
        session = ResearchSession(
            session_id=session_id,
            company_name=company_name,
            company_url=company_url,
            state=initial_state,
            created_at=time.time(),
            completed_at=None,
        )
        self._sessions[session_id] = session
        logger.info(
            "SessionManager: created new session %r for company=%r",
            session_id,
            company_name or company_url or query,
        )
        return session

    def update_session_state(self, session_id: str, state: AgentState) -> None:
        """Persist the latest ``AgentState`` back into the stored session.

        Called after each pipeline run so that follow-up questions can access
        the vector store and collected data from the previous run.

        Parameters
        ----------
        session_id:
            The session to update.
        state:
            The final ``AgentState`` produced by the research pipeline.
        """
        session = self._sessions.get(session_id)
        if session is None:
            logger.warning(
                "SessionManager.update_session_state: no session found for %r — "
                "creating a placeholder.",
                session_id,
            )
            session = ResearchSession(
                session_id=session_id,
                company_name=state.active_company,
                company_url=None,
                state=state,
                created_at=time.time(),
                completed_at=time.time(),
            )
            self._sessions[session_id] = session
            return

        session.state = state
        session.completed_at = time.time()
        # Keep company_name in sync with whatever the pipeline resolved
        if state.active_company and not session.company_name:
            session.company_name = state.active_company
        logger.debug(
            "SessionManager: updated state for session %r (active_company=%r)",
            session_id,
            state.active_company,
        )

    def mark_completed(self, session_id: str) -> None:
        """Set ``completed_at`` on the session to the current time."""
        session = self._sessions.get(session_id)
        if session is not None:
            session.completed_at = time.time()

    def has_active_session(self, session_id: str) -> bool:
        """Return True if a ResearchSession exists for *session_id*."""
        return session_id in self._sessions

    def get_active_company(self, session_id: str) -> Optional[str]:
        """Return the active company name for *session_id*, or None."""
        session = self._sessions.get(session_id)
        if session is None:
            return None
        # Prefer the state's active_company (set by classify_query_node)
        return session.state.active_company or session.company_name

    def remove_session(self, session_id: str) -> None:
        """Remove the session for *session_id* (e.g., on chat disconnect)."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.info("SessionManager: removed session %r", session_id)


# ---------------------------------------------------------------------------
# Module-level singleton — shared across all Chainlit message handlers
# ---------------------------------------------------------------------------

session_manager = SessionManager()
