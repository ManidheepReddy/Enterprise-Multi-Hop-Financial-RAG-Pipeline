"""Agentic query routing.

Classifies each incoming query into a `QueryType` and derives the retrieval
strategy (metadata filters, whether multi-hop decomposition is needed) and
the specialized prompt template to use downstream.

Two-tier approach:
  1. Fast, cheap regex/heuristic classification for unambiguous cases
     (ticker + explicit number request, explicit "compare Q2 vs Q3", etc.)
     — avoids an LLM round-trip on the common, clear-cut path.
  2. LLM fallback classification (via the Anthropic API) for ambiguous
     natural-language queries, returning structured JSON.

This mirrors the project's "Agentic Query Routing" objective: treating every
query identically wastes compute and increases hallucination risk, so cheap
queries should never pay for an LLM call they don't need.
"""
from __future__ import annotations

import json
import re

from financial_rag.models import QueryType, RouterDecision

_TICKER_PATTERN = re.compile(r"\b[A-Z]{1,5}\b")
_QUARTER_PATTERN = re.compile(r"\bQ[1-4]\b", re.IGNORECASE)
_NUMERIC_KEYWORDS = re.compile(
    r"\b(revenue|eps|net income|margin|guidance|cash flow|debt|assets|liabilities|"
    r"how much|what was the|what is the)\b",
    re.IGNORECASE,
)
_COMPARISON_KEYWORDS = re.compile(
    r"\b(compare|versus|vs\.?|change from|difference between|year[- ]over[- ]year|"
    r"quarter[- ]over[- ]quarter|trend)\b",
    re.IGNORECASE,
)
_COMMENTARY_KEYWORDS = re.compile(
    r"\b(why did|explain|outlook|strategy|management said|discussed|commentary|"
    r"risk factors|qualitative)\b",
    re.IGNORECASE,
)

_OUT_OF_DOMAIN_HINTS = re.compile(
    r"\b(weather|recipe|joke|poem|write me a|translate|sports score)\b",
    re.IGNORECASE,
)

_ROUTER_SYSTEM_PROMPT = """You are a query router for a financial-document RAG system.
Classify the user's question into exactly one category:
- numeric_lookup: a single specific figure (revenue, EPS, a ratio, a date, headcount, etc.)
- table_qa: a question best answered by reading a specific table/schedule
- cross_quarter_comparison: requires evidence from 2+ periods or documents
- executive_commentary: qualitative reasoning, strategy, outlook, risk discussion
- out_of_domain: not about financial filings/company performance at all

Also extract any ticker symbol, fiscal year, and fiscal quarter(s) mentioned.
If the question requires comparing periods, produce one focused sub-query per period.

Respond ONLY with JSON, no prose, no markdown fences:
{"query_type": "...", "ticker": "AAPL" | null, "fiscal_years": [2024, 2023],
 "fiscal_quarters": [2, 3], "sub_queries": ["...", "..."], "reasoning": "..."}
"""


class QueryRouter:
    def __init__(self, llm_client=None, model: str = "claude-sonnet-4-6"):
        """`llm_client` is an anthropic.Anthropic() instance; None disables the LLM fallback
        (heuristics-only mode), which is useful for tests and offline development."""
        self.llm_client = llm_client
        self.model = model

    def route(self, query: str) -> RouterDecision:
        heuristic = self._heuristic_route(query)
        if heuristic is not None:
            return heuristic
        if self.llm_client is not None:
            return self._llm_route(query)
        # No LLM available and heuristics were inconclusive: default to the
        # safest broad strategy rather than guessing wrong silently.
        return RouterDecision(
            query_type=QueryType.EXECUTIVE_COMMENTARY,
            reasoning="Heuristics inconclusive and no LLM router configured; defaulting to "
            "broad retrieval strategy.",
        )

    # ---- heuristic (fast path) --------------------------------------------

    def _heuristic_route(self, query: str) -> RouterDecision | None:
        if _OUT_OF_DOMAIN_HINTS.search(query):
            return RouterDecision(query_type=QueryType.OUT_OF_DOMAIN, reasoning="Matched out-of-domain keyword.")

        has_comparison = bool(_COMPARISON_KEYWORDS.search(query))
        quarters = _QUARTER_PATTERN.findall(query)
        has_numeric = bool(_NUMERIC_KEYWORDS.search(query))
        has_commentary = bool(_COMMENTARY_KEYWORDS.search(query))
        ticker_match = _TICKER_PATTERN.search(query)
        filters = {"ticker": ticker_match.group(0)} if ticker_match else {}

        if has_comparison and len(set(q.upper() for q in quarters)) >= 2:
            sub_queries = [self._sub_query_for_period(query, q) for q in quarters]
            return RouterDecision(
                query_type=QueryType.CROSS_QUARTER_COMPARISON,
                sub_queries=sub_queries,
                filters=filters,
                reasoning=f"Comparison keyword + {len(quarters)} distinct quarter references.",
            )

        if has_numeric and not has_commentary and not has_comparison:
            return RouterDecision(
                query_type=QueryType.NUMERIC_LOOKUP,
                filters=filters,
                reasoning="Matched numeric-lookup keyword pattern with no comparison/commentary signal.",
            )

        if has_commentary and not has_numeric:
            return RouterDecision(
                query_type=QueryType.EXECUTIVE_COMMENTARY,
                filters=filters,
                reasoning="Matched qualitative/commentary keyword pattern.",
            )

        # Ambiguous — let the LLM fallback (or the caller's default) decide.
        return None

    @staticmethod
    def _sub_query_for_period(original_query: str, quarter: str) -> str:
        return f"{original_query} (focus strictly on {quarter.upper()})"

    # ---- LLM fallback (slow path, ambiguous queries) ----------------------

    def _llm_route(self, query: str) -> RouterDecision:
        response = self.llm_client.messages.create(
            model=self.model,
            max_tokens=500,
            system=_ROUTER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": query}],
        )
        raw_text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            return RouterDecision(
                query_type=QueryType.EXECUTIVE_COMMENTARY,
                reasoning=f"Router LLM returned non-JSON output; defaulted. Raw: {raw_text[:200]}",
            )

        filters = {}
        if parsed.get("ticker"):
            filters["ticker"] = parsed["ticker"]
        if parsed.get("fiscal_years"):
            filters["fiscal_years"] = parsed["fiscal_years"]
        if parsed.get("fiscal_quarters"):
            filters["fiscal_quarters"] = parsed["fiscal_quarters"]

        try:
            query_type = QueryType(parsed.get("query_type", "executive_commentary"))
        except ValueError:
            query_type = QueryType.EXECUTIVE_COMMENTARY

        return RouterDecision(
            query_type=query_type,
            sub_queries=parsed.get("sub_queries") or [],
            filters=filters,
            reasoning=parsed.get("reasoning", ""),
        )
