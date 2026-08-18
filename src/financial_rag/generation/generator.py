"""Source-grounded generation.

The generator is deliberately restrictive: it is given only the retrieved
evidence chunks (never open-ended world knowledge), is required to cite a
chunk index for every factual claim, and must emit a structured refusal if
the evidence doesn't support an answer. This is what makes the evidence
graph in `evidence/evidence_graph.py` possible — every claim already carries
its chunk reference by construction, rather than being matched up after the
fact.
"""
from __future__ import annotations

import json
import re

from financial_rag.models import QueryType, RetrievedChunk

_GENERATION_SYSTEM_PROMPT = """You are a financial-analysis assistant. Answer ONLY using the
numbered evidence chunks provided. Rules:

1. Every factual sentence must end with a citation marker like [1], [2] referencing the
   evidence chunk number(s) it is based on.
2. Never state a figure, date, or claim that is not directly supported by the evidence.
3. If the evidence is insufficient to answer confidently, do not guess — respond with
   refuse=true and explain what's missing.
4. Numbers must be copied exactly as they appear in the evidence (do not recompute,
   round, or convert units unless explicitly asked).

Respond ONLY with JSON, no prose outside the JSON, no markdown fences:
{"answer": "...", "refuse": false, "refusal_reason": null, "citations_used": [1, 3],
 "confidence": 0.0-1.0}
"""

_QUERY_TYPE_GUIDANCE = {
    QueryType.NUMERIC_LOOKUP: "The user wants one specific figure. Be terse and exact.",
    QueryType.TABLE_QA: "The answer is likely inside a table; read rows/columns carefully "
    "and quote the exact cell value.",
    QueryType.CROSS_QUARTER_COMPARISON: "Compare the periods explicitly (e.g. 'Q2: $X -> "
    "Q3: $Y, a Z% change') and cite each period's evidence separately.",
    QueryType.EXECUTIVE_COMMENTARY: "Synthesize qualitative reasoning across the evidence; "
    "avoid inventing motivations not stated in the source text.",
}


def _format_evidence(chunks: list[RetrievedChunk]) -> str:
    lines = []
    for i, retrieved in enumerate(chunks, start=1):
        c = retrieved.chunk
        loc = f"doc={c.doc_id} page={c.page_number}"
        if c.section_title:
            loc += f" section={c.section_title}"
        lines.append(f"[{i}] ({loc})\n{c.text}")
    return "\n\n".join(lines)


class Generator:
    def __init__(self, llm_client, model: str = "claude-sonnet-4-6"):
        self.llm_client = llm_client
        self.model = model

    def generate(
        self,
        query: str,
        query_type: QueryType,
        evidence: list[RetrievedChunk],
        max_tokens: int = 1000,
    ) -> dict:
        """Returns the parsed JSON dict: answer, refuse, refusal_reason, citations_used, confidence."""
        if not evidence:
            return {
                "answer": "",
                "refuse": True,
                "refusal_reason": "No evidence retrieved for this query.",
                "citations_used": [],
                "confidence": 0.0,
            }

        guidance = _QUERY_TYPE_GUIDANCE.get(query_type, "")
        user_message = (
            f"Question: {query}\n\n"
            f"Guidance: {guidance}\n\n"
            f"Evidence:\n{_format_evidence(evidence)}"
        )

        response = self.llm_client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=_GENERATION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        raw_text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        return self._parse_response(raw_text)

    @staticmethod
    def _parse_response(raw_text: str) -> dict:
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            return {
                "answer": "",
                "refuse": True,
                "refusal_reason": f"Generator returned malformed output: {raw_text[:200]}",
                "citations_used": [],
                "confidence": 0.0,
            }
        parsed.setdefault("refuse", False)
        parsed.setdefault("refusal_reason", None)
        parsed.setdefault("citations_used", [])
        parsed.setdefault("confidence", 0.0)
        return parsed

    @staticmethod
    def extract_citation_indices(answer_text: str) -> list[int]:
        """Fallback extraction of [N] markers if the model didn't populate citations_used."""
        return [int(n) for n in re.findall(r"\[(\d+)\]", answer_text)]
