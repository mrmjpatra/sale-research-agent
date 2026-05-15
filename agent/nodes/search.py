"""
Search node for the Sales Research Agent LangGraph pipeline.

Calls the search tool and emits status messages before and after the API
call, then returns updated state keys.

Requirements: 2.1, 8.1, 8.3
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from urllib.parse import urlparse

from agent.models import AgentState
from agent.tools.search import search_company

logger = logging.getLogger(__name__)


async def search_node(state: AgentState) -> dict:
    """Execute the search step of the research pipeline.

    Emits a status message before calling the search tool, then emits a
    follow-up message indicating which API(s) were used.  Returns a partial
    state dict with updated ``search_urls``, ``search_snippets``, and
    ``status_messages``.

    Parameters
    ----------
    state:
        The current ``AgentState``.

    Returns
    -------
    dict
        Partial state update with keys:
        - ``search_urls``      — list of discovered URLs.
        - ``search_snippets``  — list of text snippets.
        - ``status_messages``  — full updated list (existing + new messages).
    """
    messages: list[str] = list(state.status_messages)

    # Use the extracted company name (active_company) for the search query,
    # not the raw user input which may contain filler words like
    # "search about" or "tell me about" that confuse search APIs.
    company = state.active_company or state.query

    start_msg = f"Searching for {company}..."
    messages.append(start_msg)
    logger.info(start_msg)

    started = time.perf_counter()
    queries = _build_research_queries(company)
    messages.append("Running targeted source-priority searches...")

    async def _run_one(query: str) -> dict:
        try:
            return await search_company(query)
        except Exception as exc:  # noqa: BLE001
            logger.info("search_node: query failed %r: %s", query, exc)
            return {"search_urls": [], "search_snippets": []}

    results_list = await asyncio.gather(*[_run_one(q) for q in queries])
    urls, snippets = _merge_ranked_results(results_list, company)

    # Focused LinkedIn retry if still absent.
    if not any("linkedin.com/company/" in u for u in urls):
        li_query = f'"{company}" site:linkedin.com/company'
        li_results = await _run_one(li_query)
        urls, snippets = _merge_ranked_results(
            [
                {"search_urls": urls, "search_snippets": snippets},
                li_results,
            ],
            company,
        )

    # Decision logic: listed company signal and evidence completeness.
    is_listed = _has_listed_signal(snippets + urls)
    has_linkedin = any("linkedin.com/company/" in u for u in urls)
    has_official_site = any(_is_probable_company_site(company, u) for u in urls)
    messages.append(
        f"Source checks — LinkedIn: {'yes' if has_linkedin else 'no'}, "
        f"Official site: {'yes' if has_official_site else 'no'}, "
        f"Listed NSE/BSE: {'yes' if is_listed else 'no'}."
    )

    if is_listed:
        messages.append("Detected listed-company signals; prioritizing filing/revenue evidence.")
        urls, snippets = await _augment_listed_company_evidence(company, urls, snippets)

    # Conditional deep-fetch planning for weak tech evidence
    if has_official_site and not _has_tech_signal(urls, snippets):
        urls = _augment_tech_discovery_paths(company, urls)
        messages.append("Tech evidence weak; added /careers, /integrations, /api paths for crawl.")

    duration_ms = (time.perf_counter() - started) * 1000
    coverage_hits = sum(
        [
            1 if has_linkedin else 0,
            1 if has_official_site else 0,
            1 if _has_news_signal(urls, snippets) else 0,
            1 if _has_funding_signal(urls, snippets) else 0,
            1 if _has_tech_signal(urls, snippets) else 0,
        ]
    )
    confidence = min(1.0, 0.2 + (coverage_hits * 0.16) + min(len(snippets), 10) * 0.02)
    fast_path = confidence >= 0.8 and len(snippets) >= 4

    # Emit a status message describing which API(s) produced results.
    if urls:
        done_msg = f"Search complete — found {len(urls)} result(s) for {company}."
    else:
        done_msg = f"Search returned no results for {company}."
    messages.append(done_msg)
    logger.info(done_msg)

    return {
        "search_urls": urls,
        "search_snippets": snippets,
        "fast_path": fast_path,
        "confidence_score": confidence,
        "timings_ms": {**state.timings_ms, "search_duration_ms": duration_ms},
        "status_messages": messages,
    }


def _looks_like_url(text: str) -> bool:
    """Return True if text looks like a URL rather than a company name."""
    return text.startswith("http://") or text.startswith("https://") or text.startswith("www.")


def _build_research_queries(company: str) -> list[str]:
    base = company if _looks_like_url(company) else f'"{company}"'
    return [
        f"{base} company overview size industry headquarters",
        f"{base} site:linkedin.com/company",
        f"{base} official website products services",
        f"{base} logistics technology stack careers integrations api",
        f"{base} funding OR revenue OR acquisition 2024 OR 2025",
        f"{base} pain points OR challenges OR digital transformation",
        f"{base} NSE OR annual report OR BSE filing",
        f"{base} crunchbase tracxn",
        f"{base} india employees headcount linkedin",
    ]


def _merge_ranked_results(results_list: list[dict], company: str) -> tuple[list[str], list[str]]:
    combined_urls: list[str] = []
    combined_snippets: list[str] = []
    for result in results_list:
        combined_urls.extend(result.get("search_urls", []))
        combined_snippets.extend(result.get("search_snippets", []))

    seen: set[str] = set()
    unique_urls: list[str] = []
    for u in combined_urls:
        if u and u not in seen:
            seen.add(u)
            unique_urls.append(u)

    scored = sorted(unique_urls, key=lambda u: _source_score(company, u), reverse=True)
    return scored[:20], combined_snippets[:24]


def _source_score(company: str, url: str) -> float:
    u = url.lower()
    score = 0.0
    if "linkedin.com/company/" in u:
        score += 100
    if any(x in u for x in ["crunchbase.com", "tracxn.com"]):
        score += 85
    if any(x in u for x in ["nseindia.com", "bseindia.com"]):
        score += 80
    if any(x in u for x in ["news", "press", "blog"]):
        score += 40
    if _is_probable_company_site(company, url):
        score += 90
    if any(x in u for x in ["/careers", "/integrations", "/api", "/about"]):
        score += 20
    return score


def _is_probable_company_site(company: str, url: str) -> bool:
    company_slug = re.sub(r"[^a-z0-9]+", "", company.lower())
    host = (urlparse(url).hostname or "").lower().replace("www.", "")
    host_compact = re.sub(r"[^a-z0-9]+", "", host)
    return bool(company_slug and company_slug[:8] in host_compact)


def _has_listed_signal(texts: list[str]) -> bool:
    blob = " ".join(texts).lower()
    return any(k in blob for k in ["nse", "bse", "annual report", "listed", "stock exchange"])


def _has_news_signal(urls: list[str], snippets: list[str]) -> bool:
    blob = (" ".join(urls) + " " + " ".join(snippets)).lower()
    return any(k in blob for k in ["news", "press release", "acquisition", "launch", "hiring"])


def _has_funding_signal(urls: list[str], snippets: list[str]) -> bool:
    blob = (" ".join(urls) + " " + " ".join(snippets)).lower()
    return any(k in blob for k in ["funding", "revenue", "series", "crunchbase", "tracxn"])


def _has_tech_signal(urls: list[str], snippets: list[str]) -> bool:
    blob = (" ".join(urls) + " " + " ".join(snippets)).lower()
    return any(k in blob for k in ["tech stack", "api", "integration", "careers", "engineering"])


async def _augment_listed_company_evidence(
    company: str,
    urls: list[str],
    snippets: list[str],
) -> tuple[list[str], list[str]]:
    extra_queries = [
        f'"{company}" annual report pdf',
        f'"{company}" investor relations',
        f'"{company}" nse filing',
        f'"{company}" bse filing',
    ]
    tasks = [search_company(q) for q in extra_queries]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    merged = [{"search_urls": urls, "search_snippets": snippets}]
    for r in results:
        if isinstance(r, Exception):
            continue
        merged.append(r)
    return _merge_ranked_results(merged, company)


def _augment_tech_discovery_paths(company: str, urls: list[str]) -> list[str]:
    base = _best_company_base_url(company, urls)
    if not base:
        return urls
    candidates = [
        f"{base}/careers",
        f"{base}/jobs",
        f"{base}/integrations",
        f"{base}/api",
        f"{base}/developers",
        f"{base}/technology",
    ]
    out = list(urls)
    seen = set(out)
    for c in candidates:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def _best_company_base_url(company: str, urls: list[str]) -> str | None:
    scored: list[tuple[float, str]] = []
    for u in urls:
        if not _is_probable_company_site(company, u):
            continue
        parsed = urlparse(u)
        if not parsed.scheme or not parsed.netloc:
            continue
        root = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
        score = _source_score(company, u)
        scored.append((score, root))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]
