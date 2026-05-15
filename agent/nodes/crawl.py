"""
Crawl node for the Sales Research Agent LangGraph pipeline.

Iterates over ``state.search_urls``, crawls each URL, emits per-URL status
messages, and returns updated state keys.

Requirements: 2.2, 2.4, 8.1, 8.3
"""

from __future__ import annotations

import logging
import re
import time
import asyncio
import os

from agent.models import AgentState, CrawledPage
from agent.tools.crawl import crawl_url

logger = logging.getLogger(__name__)
_CRAWL_NODE_CONCURRENCY = int(os.environ.get("CRAWL_CONCURRENCY", "6"))


async def crawl_node(state: AgentState) -> dict:
    """Execute the crawl step of the research pipeline.

    For each URL in ``state.search_urls``:
    - Emits a status message before crawling (e.g. "Reading <url>...").
    - Calls ``crawl_url(url)`` from the crawl tool.
    - On failure (``source == "error"``), emits a failure status message and
      records the URL in ``crawl_errors``.
    - On success, appends the ``CrawledPage`` to ``crawled_pages``.

    Parameters
    ----------
    state:
        The current ``AgentState``.

    Returns
    -------
    dict
        Partial state update with keys:
        - ``crawled_pages``  — list of successfully crawled pages.
        - ``crawl_errors``   — list of error strings for failed URLs.
        - ``status_messages`` — full updated list (existing + new messages).
    """
    messages: list[str] = list(state.status_messages)
    crawled_pages: list[CrawledPage] = list(state.crawled_pages)
    crawl_errors: list[str] = list(state.crawl_errors)

    urls = state.search_urls

    if not urls:
        no_urls_msg = "No URLs to crawl."
        messages.append(no_urls_msg)
        logger.info(no_urls_msg)
        return {
            "crawled_pages": crawled_pages,
            "crawl_errors": crawl_errors,
            "status_messages": messages,
        }

    start = time.perf_counter()
    messages.append(f"Crawling {len(urls)} URL(s) in parallel...")
    sem = asyncio.Semaphore(_CRAWL_NODE_CONCURRENCY)
    per_url_ms: dict[str, float] = {}
    new_pages: list[CrawledPage] = []
    new_errors: list[str] = []

    async def _one(url: str) -> None:
        async with sem:
            one_start = time.perf_counter()
            page = await crawl_url(url)
            per_url_ms[url] = (time.perf_counter() - one_start) * 1000
            if page.source == "error":
                new_errors.append(f"Failed to crawl: {url}")
            else:
                new_pages.append(page)

    await asyncio.gather(*[_one(url) for url in urls])
    crawled_pages.extend(new_pages)
    crawl_errors.extend(new_errors)

    for page in sorted(new_pages, key=lambda p: p.url):
        messages.append(f"Crawled {page.url} via {page.source}.")
    for error in sorted(new_errors):
        messages.append(error)

    summaries = [_compact_page_summary(p) for p in new_pages if p.content_markdown.strip()]
    if summaries:
        messages.append(f"Prepared {len(summaries)} compact page summaries.")
    total_ms = (time.perf_counter() - start) * 1000

    return {
        "crawled_pages": crawled_pages,
        "crawl_errors": crawl_errors,
        "page_summaries": list(state.page_summaries) + summaries,
        "timings_ms": {
            **state.timings_ms,
            "crawl_duration_ms": total_ms,
            **{f"crawl_url_ms:{k}": v for k, v in per_url_ms.items()},
        },
        "status_messages": messages,
    }


def _compact_page_summary(page: CrawledPage, max_chars: int = 600) -> str:
    text = re.sub(r"\s+", " ", page.content_markdown).strip()
    head = text[:max_chars]
    return f"URL: {page.url}\nSummary: {head}"
