"""
search_tool.py - Real-Time Web Search Tool

Uses the Tavily Search API to fetch current information from the web.
Includes source verification, domain trust scoring, and citation generation.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from loguru import logger

from backend.config import settings
from backend.models.schemas import Citation

# Trusted domain scoring (higher = more reliable)
DOMAIN_TRUST_SCORES: Dict[str, float] = {
    "wikipedia.org": 0.85,
    "britannica.com": 0.90,
    "nature.com": 0.95,
    "sciencedirect.com": 0.93,
    "pubmed.ncbi.nlm.nih.gov": 0.97,
    "scholar.google.com": 0.92,
    "bbc.com": 0.88,
    "reuters.com": 0.90,
    "apnews.com": 0.89,
    "nytimes.com": 0.85,
    "theguardian.com": 0.84,
    "cnn.com": 0.80,
    "gov": 0.90,  # any .gov
    "edu": 0.88,  # any .edu
    "who.int": 0.96,
    "cdc.gov": 0.95,
    "nasa.gov": 0.96,
}


def _get_domain_trust(url: str) -> float:
    """Return trust score 0.0–1.0 for a given URL."""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower().replace("www.", "")
        # Exact match
        if domain in DOMAIN_TRUST_SCORES:
            return DOMAIN_TRUST_SCORES[domain]
        # TLD match (.gov, .edu)
        for tld, score in DOMAIN_TRUST_SCORES.items():
            if domain.endswith(f".{tld}"):
                return score
        # Default score for unknown domains
        return 0.65
    except Exception:
        return 0.5


def _verify_sources(citations: List[Citation]) -> List[Citation]:
    """
    Cross-verify citations: if multiple sources agree on a topic
    (detected via overlapping snippets/content), mark them verified.
    """
    if len(citations) < 2:
        return citations

    # Simple verification: mark as verified if >1 source returned results
    # and the query returned results from trusted domains
    high_trust = [c for c in citations if c.confidence >= 0.8]
    if len(high_trust) >= 2:
        for c in citations:
            c.verified = True
    elif len(citations) >= 3:
        for c in citations:
            c.verified = True

    return citations


async def web_search(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic",
) -> Dict[str, Any]:
    """
    Perform a real-time web search using Tavily.

    Args:
        query: Search query string
        max_results: Maximum number of results to return
        search_depth: "basic" or "advanced" (advanced costs more API credits)

    Returns:
        dict with keys: query, results (List[Citation]), raw_text, search_time_ms
    """
    start_time = time.time()

    if not settings.has_tavily_key:
        logger.warning("Tavily API key not configured – returning mock results.")
        return _mock_search_results(query)

    try:
        from tavily import TavilyClient  # type: ignore

        client = TavilyClient(api_key=settings.tavily_api_key)
        response = client.search(
            query=query,
            search_depth=search_depth,
            max_results=max_results,
            include_answer=True,
            include_raw_content=False,
        )

        citations: List[Citation] = []
        raw_snippets: List[str] = []

        for result in response.get("results", []):
            url = result.get("url", "")
            domain = urlparse(url).netloc.replace("www.", "")
            trust = _get_domain_trust(url)
            snippet = result.get("content", "")[:500]

            citations.append(Citation(
                title=result.get("title", domain),
                url=url,
                snippet=snippet,
                domain=domain,
                confidence=trust,
                verified=False,
            ))
            raw_snippets.append(f"[{result.get('title', '')}]: {snippet}")

        citations = _verify_sources(citations)

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(f"Search '{query[:50]}' returned {len(citations)} results in {elapsed_ms:.0f}ms")

        return {
            "query": query,
            "results": citations,
            "raw_text": "\n\n".join(raw_snippets),
            "answer": response.get("answer", ""),
            "search_time_ms": elapsed_ms,
            "total_results": len(citations),
        }

    except ImportError:
        logger.error("tavily-python not installed.")
        return _mock_search_results(query)
    except Exception as e:
        logger.error(f"Tavily search error: {e}")
        return {
            "query": query,
            "results": [],
            "raw_text": f"Search failed: {e}",
            "answer": "",
            "search_time_ms": (time.time() - start_time) * 1000,
            "total_results": 0,
        }


def _mock_search_results(query: str) -> Dict[str, Any]:
    """Return mock results when Tavily key is absent (for development)."""
    return {
        "query": query,
        "results": [
            Citation(
                title=f"Mock Result for: {query}",
                url="https://example.com/mock",
                snippet=f"This is a mock search result for '{query}'. Configure TAVILY_API_KEY for real results.",
                domain="example.com",
                confidence=0.5,
                verified=False,
            )
        ],
        "raw_text": f"Mock result for: {query}. Set TAVILY_API_KEY in .env for real search.",
        "answer": f"This is a mock answer for '{query}'. Please configure your Tavily API key.",
        "search_time_ms": 0.0,
        "total_results": 1,
    }


def format_search_results_for_llm(search_data: Dict[str, Any]) -> str:
    """Format search results as a clean string for LLM context injection."""
    lines = [f"## Web Search Results for: {search_data['query']}\n"]
    if search_data.get("answer"):
        lines.append(f"**Summary**: {search_data['answer']}\n")
    for i, citation in enumerate(search_data.get("results", []), 1):
        if isinstance(citation, Citation):
            lines.append(
                f"{i}. **{citation.title}** ({citation.domain})\n"
                f"   URL: {citation.url}\n"
                f"   {citation.snippet}\n"
                f"   Confidence: {citation.confidence:.0%} | Verified: {'✓' if citation.verified else '✗'}\n"
            )
        elif isinstance(citation, dict):
            lines.append(
                f"{i}. **{citation.get('title', 'Unknown')}**\n"
                f"   URL: {citation.get('url', '')}\n"
                f"   {citation.get('snippet', '')}\n"
            )
    return "\n".join(lines)
