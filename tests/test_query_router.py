from financial_rag.models import QueryType
from financial_rag.routing.query_router import QueryRouter


def test_numeric_lookup_detected_without_llm():
    router = QueryRouter(llm_client=None)
    decision = router.route("What was AAPL revenue in Q2?")
    assert decision.query_type == QueryType.NUMERIC_LOOKUP
    assert decision.filters.get("ticker") == "AAPL"


def test_cross_quarter_comparison_produces_sub_queries():
    router = QueryRouter(llm_client=None)
    decision = router.route("Compare MSFT guidance in Q2 vs Q3")
    assert decision.query_type == QueryType.CROSS_QUARTER_COMPARISON
    assert len(decision.sub_queries) == 2
    assert all("MSFT" in q for q in decision.sub_queries)


def test_out_of_domain_query_refused_by_router():
    router = QueryRouter(llm_client=None)
    decision = router.route("Tell me a joke about accountants")
    assert decision.query_type == QueryType.OUT_OF_DOMAIN


def test_commentary_query_detected():
    router = QueryRouter(llm_client=None)
    decision = router.route("Why did management change its full-year outlook?")
    assert decision.query_type == QueryType.EXECUTIVE_COMMENTARY


def test_ambiguous_query_with_no_llm_defaults_safely():
    router = QueryRouter(llm_client=None)
    decision = router.route("Tell me about the company")
    # No heuristic keyword matched and no LLM configured -> safe default, not a crash.
    assert decision.query_type == QueryType.EXECUTIVE_COMMENTARY
    assert "no LLM" in decision.reasoning or "Heuristics" in decision.reasoning
