"""
Crawl tool for the Sales Research Agent.

Provides ``crawl_url(url)`` which attempts Firecrawl first (returns clean
Markdown) and falls back to Crawlee ``PlaywrightCrawler`` if Firecrawl fails
or returns empty content.  After two total failures the URL is skipped and
the error is recorded (Requirements 2.2, 2.4, 9.2).

``crawl_urls(urls)`` iterates over a list of URLs, separating successful
``CrawledPage`` objects from failed URL strings.

Environment variables
---------------------
FIRECRAWL_API_KEY  — API key for the Firecrawl scraping service.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

from agent.cache import AsyncTTLCache
from agent.models import CrawledPage

logger = logging.getLogger(__name__)
_CRAWL_CONCURRENCY = int(os.environ.get("CRAWL_CONCURRENCY", "6"))
_CRAWL_TIMEOUT_SECONDS = float(os.environ.get("CRAWL_TIMEOUT_SECONDS", "8"))
_CRAWL_RETRIES = int(os.environ.get("CRAWL_RETRIES", "1"))
_CRAWL_CACHE_TTL_SECONDS = int(os.environ.get("CRAWL_CACHE_TTL_SECONDS", "3600"))
_crawl_cache: AsyncTTLCache[CrawledPage] = AsyncTTLCache(ttl_seconds=_CRAWL_CACHE_TTL_SECONDS)


def _cache_enabled() -> bool:
    return "PYTEST_CURRENT_TEST" not in os.environ


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


async def _crawl_with_firecrawl(url: str) -> str:
    """Attempt to scrape *url* with Firecrawl and return clean Markdown.

    Raises
    ------
    Exception
        Any exception raised by the Firecrawl client is propagated so that
        the caller can apply fallback logic.
    """
    from firecrawl import FirecrawlApp  # type: ignore[import-untyped]

    api_key = os.environ.get("FIRECRAWL_API_KEY", "")
    app = FirecrawlApp(api_key=api_key)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: app.scrape_url(url, params={"formats": ["markdown"]}),
    )

    content = result.get("markdown", "") if result else ""
    return content or ""


async def _crawl_with_playwright(url: str) -> str:
    """Scrape *url* with Crawlee's ``PlaywrightCrawler`` and return page text.

    Raises
    ------
    Exception
        Any exception raised during crawling is propagated to the caller.
    """
    from crawlee.crawlers import (  # type: ignore[import-untyped]
        PlaywrightCrawler,
        PlaywrightCrawlingContext,
    )

    content: str = ""

    async def request_handler(context: PlaywrightCrawlingContext) -> None:
        nonlocal content
        content = await context.page.inner_text("body")

    crawler = PlaywrightCrawler(max_requests_per_crawl=1)
    crawler.router.default_handler(request_handler)
    await crawler.run([url])
    return content or ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def crawl_url(url: str) -> CrawledPage:
    """Fetch *url* and return a ``CrawledPage`` with clean Markdown content.

    Strategy
    --------
    1. Attempt Firecrawl.  If it returns non-empty Markdown, return immediately
       with ``source="firecrawl"``.
    2. If Firecrawl raises *or* returns empty content, fall back to Crawlee
       ``PlaywrightCrawler``.  If Crawlee returns non-empty content, return
       with ``source="crawlee"``.
    3. After two total failures (Firecrawl + Crawlee), return a
       ``CrawledPage`` with ``source="error"`` and empty ``content_markdown``
       (Requirement 9.2).

    Parameters
    ----------
    url:
        The fully-qualified URL to crawl.

    Returns
    -------
    CrawledPage
        Always returns a ``CrawledPage``; check ``source`` to detect failures.
    """
    if _cache_enabled():
        cached = await _crawl_cache.get(url)
        if cached is not None:
            return cached

    # --- Attempt 1: Firecrawl ---
    logger.info("Crawling with Firecrawl: %s", url)
    firecrawl_content: str | None = None
    try:
        firecrawl_content = await _crawl_with_firecrawl(url)
    except Exception as exc:
        logger.warning("Firecrawl failed for %s: %s — falling back to Crawlee", url, exc)

    if firecrawl_content:
        logger.info("Firecrawl succeeded for %s (%d chars)", url, len(firecrawl_content))
        page = CrawledPage(
            url=url,
            content_markdown=firecrawl_content,
            source="firecrawl",
            http_status=200,
        )
        if _cache_enabled():
            await _crawl_cache.set(url, page)
        return page

    if firecrawl_content is not None:
        # Firecrawl returned empty string (no exception) — still fall back.
        logger.warning("Firecrawl returned empty content for %s — falling back to Crawlee", url)

    # --- Attempt 2: Crawlee PlaywrightCrawler ---
    logger.info("Crawling with Crawlee (Playwright): %s", url)
    try:
        crawlee_content = await _crawl_with_playwright(url)
    except Exception as exc:
        logger.warning(
            "Crawlee also failed for %s: %s — skipping URL after 2 failures",
            url,
            exc,
        )
        return CrawledPage(url=url, content_markdown="", source="error", http_status=None)

    if crawlee_content:
        logger.info("Crawlee succeeded for %s (%d chars)", url, len(crawlee_content))
        page = CrawledPage(
            url=url,
            content_markdown=crawlee_content,
            source="crawlee",
            http_status=200,
        )
        if _cache_enabled():
            await _crawl_cache.set(url, page)
        return page

    # Crawlee returned empty content — treat as second failure.
    logger.warning(
        "Crawlee returned empty content for %s — skipping URL after 2 failures",
        url,
    )
    return CrawledPage(url=url, content_markdown="", source="error", http_status=None)


async def _crawl_with_retry(url: str) -> CrawledPage:
    for attempt in range(_CRAWL_RETRIES + 1):
        try:
            return await asyncio.wait_for(crawl_url(url), timeout=_CRAWL_TIMEOUT_SECONDS)
        except Exception as exc:  # noqa: BLE001
            if attempt >= _CRAWL_RETRIES:
                logger.warning("crawl failed for %s after %d attempt(s): %s", url, attempt + 1, exc)
                return CrawledPage(url=url, content_markdown="", source="error", http_status=None)
            await asyncio.sleep(0.2 * (attempt + 1))
    return CrawledPage(url=url, content_markdown="", source="error", http_status=None)


async def crawl_urls_with_metrics(
    urls: list[str],
) -> tuple[list[CrawledPage], list[str], dict[str, float]]:
    """Crawl each URL in *urls* and separate successes from failures.

    Parameters
    ----------
    urls:
        List of fully-qualified URLs to crawl.

    Returns
    -------
    tuple[list[CrawledPage], list[str]]
        A 2-tuple of:
        - ``crawled_pages`` — pages where ``source != "error"``.
        - ``crawl_errors``  — error strings of the form
          ``"Failed to crawl: {url}"`` for each URL that could not be fetched.
    """
    crawled_pages: list[CrawledPage] = []
    crawl_errors: list[str] = []
    per_url_ms: dict[str, float] = {}
    sem = asyncio.Semaphore(_CRAWL_CONCURRENCY)

    async def _one(url: str) -> tuple[str, CrawledPage]:
        async with sem:
            start = time.perf_counter()
            page = await _crawl_with_retry(url)
            per_url_ms[url] = (time.perf_counter() - start) * 1000
            return url, page

    tasks = [_one(url) for url in urls]
    for url, page in await asyncio.gather(*tasks):
        if page.source == "error":
            error_msg = f"Failed to crawl: {url}"
            crawl_errors.append(error_msg)
        else:
            crawled_pages.append(page)

    return crawled_pages, crawl_errors, per_url_ms


async def crawl_urls(urls: list[str]) -> tuple[list[CrawledPage], list[str]]:
    crawled_pages, crawl_errors, _ = await crawl_urls_with_metrics(urls)
    return crawled_pages, crawl_errors
