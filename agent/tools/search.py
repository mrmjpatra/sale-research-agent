"""
Search tool for the Sales Research Agent.

Provides ``search_company(query)`` which calls Tavily first and falls back to
Serper if Tavily fails or returns fewer than 3 results.  Each API call that
raises an exception is retried exactly once after a 5-second delay before that
source is marked unavailable (Requirement 9.1).

Environment variables
---------------------
TAVILY_API_KEY  — API key for the Tavily search service.
SERPER_API_KEY  — API key for the Serper (Google Search) service.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

from agent.cache import AsyncTTLCache

logger = logging.getLogger(__name__)

# Minimum number of results Tavily must return before we consider it sufficient.
_TAVILY_MIN_RESULTS = 3

# Delay (seconds) before retrying a failed API call (Requirement 9.1).
_RETRY_DELAY_SECONDS = 5
_SEARCH_CACHE_TTL_SECONDS = int(os.environ.get("SEARCH_CACHE_TTL_SECONDS", "900"))
_search_cache: AsyncTTLCache[dict[str, list[str]]] = AsyncTTLCache(
    ttl_seconds=_SEARCH_CACHE_TTL_SECONDS
)


def _cache_enabled() -> bool:
    return "PYTEST_CURRENT_TEST" not in os.environ


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_tavily_results(raw: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Extract URLs and snippets from a Tavily results list."""
    urls: list[str] = []
    snippets: list[str] = []
    for item in raw:
        url = item.get("url", "")
        content = item.get("content", "") or item.get("snippet", "")
        if url:
            urls.append(url)
        if content:
            snippets.append(content)
    return {"search_urls": urls, "search_snippets": snippets}


def _parse_serper_results(raw: dict[str, Any]) -> dict[str, list[str]]:
    """Extract URLs and snippets from a Serper (GoogleSearch) response dict."""
    urls: list[str] = []
    snippets: list[str] = []

    # Serper returns results under the "organic" key.
    organic = raw.get("organic", [])
    for item in organic:
        url = item.get("link", "")
        snippet = item.get("snippet", "")
        if url:
            urls.append(url)
        if snippet:
            snippets.append(snippet)

    return {"search_urls": urls, "search_snippets": snippets}


async def _call_tavily(query: str) -> list[dict[str, Any]]:
    """Call the Tavily API and return the raw results list.

    Raises
    ------
    Exception
        Any exception raised by the Tavily client is propagated to the caller
        so that retry / fallback logic can handle it.
    """
    from tavily import TavilyClient  # type: ignore[import-untyped]

    api_key = os.environ.get("TAVILY_API_KEY", "")
    client = TavilyClient(api_key=api_key)

    # TavilyClient.search is synchronous; run it in a thread pool so we don't
    # block the event loop.
    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(
        None,
        lambda: client.search(query, max_results=10),
    )

    # The response is a dict with a "results" key containing a list of dicts.
    return response.get("results", [])


async def _call_serper(query: str) -> dict[str, Any]:
    """Call the Serper (Google Search) API and return the raw response dict.

    Raises
    ------
    Exception
        Any exception raised by the Serper client is propagated to the caller.
    """
    from serpapi import GoogleSearch  # type: ignore[import-untyped]

    api_key = os.environ.get("SERPER_API_KEY", "")

    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(
        None,
        lambda: GoogleSearch({"q": query, "api_key": api_key}).get_dict(),
    )
    return response


async def _try_with_retry(coro_factory, source_name: str):
    """Attempt an async call; retry once after ``_RETRY_DELAY_SECONDS`` on failure.

    Parameters
    ----------
    coro_factory:
        A zero-argument callable that returns a coroutine (i.e. an async
        function call).  Called twice at most.
    source_name:
        Human-readable name used in log messages (e.g. "Tavily", "Serper").

    Returns
    -------
    The result of the successful call, or ``None`` if both attempts fail.
    """
    for attempt in (1, 2):
        try:
            return await coro_factory()
        except Exception as exc:
            if attempt == 1:
                logger.warning(
                    "%s search failed (attempt %d): %s — retrying in %d s",
                    source_name,
                    attempt,
                    exc,
                    _RETRY_DELAY_SECONDS,
                )
                await asyncio.sleep(_RETRY_DELAY_SECONDS)
            else:
                logger.warning(
                    "%s search failed (attempt %d): %s — marking source unavailable",
                    source_name,
                    attempt,
                    exc,
                )
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def search_company(query: str) -> dict[str, list[str]]:
    """Search for company information using Tavily, falling back to Serper.

    Strategy
    --------
    1. Call Tavily.  If it raises, retry once after 5 s.
    2. If Tavily returns ≥ 3 results, return those results immediately.
    3. Otherwise (Tavily unavailable *or* returned < 3 results), call Serper.
       If Serper raises, retry once after 5 s.
    4. Merge any Tavily results with Serper results (Tavily first, deduped by URL).
    5. If both sources are unavailable, return empty lists.

    Parameters
    ----------
    query:
        The search query string (e.g. a company name or URL).

    Returns
    -------
    dict with keys:
        ``search_urls``     — list of discovered URLs.
        ``search_snippets`` — list of text snippets corresponding to those URLs.
    """
    started = time.perf_counter()
    if _cache_enabled():
        cached = await _search_cache.get(query)
        if cached is not None:
            logger.info("search_company: cache hit for query=%r", query)
            return cached

    tavily_results: list[dict[str, Any]] | None = None
    serper_response: dict[str, Any] | None = None

    # --- Step 1: Try Tavily ---
    logger.info("Searching with Tavily: %r", query)
    raw = await _try_with_retry(lambda: _call_tavily(query), "Tavily")
    if raw is not None:
        tavily_results = raw

    # --- Step 2: Decide whether Tavily results are sufficient ---
    if tavily_results is not None and len(tavily_results) >= _TAVILY_MIN_RESULTS:
        logger.info("Tavily returned %d results — using Tavily only", len(tavily_results))
        return _parse_tavily_results(tavily_results)

    # --- Step 3: Fall back to Serper ---
    if tavily_results is None:
        logger.info("Tavily unavailable — falling back to Serper")
    else:
        logger.info(
            "Tavily returned only %d result(s) (< %d) — falling back to Serper",
            len(tavily_results),
            _TAVILY_MIN_RESULTS,
        )

    logger.info("Searching with Serper: %r", query)
    raw_serper = await _try_with_retry(lambda: _call_serper(query), "Serper")
    if raw_serper is not None:
        serper_response = raw_serper

    # --- Step 4: Merge results ---
    tavily_parsed = _parse_tavily_results(tavily_results) if tavily_results else {"search_urls": [], "search_snippets": []}
    serper_parsed = _parse_serper_results(serper_response) if serper_response else {"search_urls": [], "search_snippets": []}

    # Merge: Tavily first, then Serper entries whose URLs aren't already present.
    seen_urls: set[str] = set(tavily_parsed["search_urls"])
    merged_urls: list[str] = list(tavily_parsed["search_urls"])
    merged_snippets: list[str] = list(tavily_parsed["search_snippets"])

    for url, snippet in zip(serper_parsed["search_urls"], serper_parsed["search_snippets"]):
        if url not in seen_urls:
            seen_urls.add(url)
            merged_urls.append(url)
            merged_snippets.append(snippet)

    if not merged_urls:
        logger.warning("Both Tavily and Serper are unavailable or returned no results for query: %r", query)

    result = {"search_urls": merged_urls, "search_snippets": merged_snippets}
    if _cache_enabled():
        await _search_cache.set(query, result)
    logger.info("search_company: done in %.1f ms", (time.perf_counter() - started) * 1000)
    return result
