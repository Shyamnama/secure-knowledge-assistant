"""LangGraph agent: route -> retrieve -> grade -> (rewrite once) -> generate -> validate citations | refuse.

The caller's Principal travels in the graph state and is passed to KnowledgeService on every
retrieval. It is never shown to the LLM, and nothing the LLM outputs can change it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent.llm import StructuredLLM
from app.agent.prompts import (
    GENERATOR_SYSTEM,
    GRADER_SYSTEM,
    REFUSAL,
    REWRITE_SYSTEM,
    ROUTER_SYSTEM,
    SMALLTALK_REPLY,
    DraftAnswer,
    GradeDecision,
    RewrittenQuery,
    RouteDecision,
    render_documents,
)
from app.config import Settings
from app.retrieval.retriever import Hit
from app.retrieval.service import KnowledgeService
from app.security.auth import Principal

log = logging.getLogger(__name__)
MAX_REWRITES = 1


class AgentState(TypedDict, total=False):
    question: str
    principal: Principal
    route: str
    query: str
    rewrites: int
    hits: list[Hit]
    relevant: list[Hit]
    grade_note: str
    answer: str
    citations: list[dict]
    outcome: str          # answered | refused | smalltalk
    trace: list[str]      # node names visited, for debugging and the eval report


@dataclass
class AskResult:
    answer: str
    citations: list[dict]
    outcome: str
    trace: list[str] = field(default_factory=list)


def _excerpts(hits: list[Hit]) -> list[tuple[str, Any]]:
    return [(f"S{i}", h.chunk) for i, h in enumerate(hits, start=1)]


def _citation(chunk) -> dict:
    return {
        "doc_id": chunk.doc_id,
        "title": chunk.title,
        "version": chunk.version,
        "section_id": chunk.section_id,
        "section": chunk.section,
    }


def format_citation(c: dict) -> str:
    return f"{c['title']} (v{c['version']}) › {c['section']}"


def build_graph(service: KnowledgeService, llm: StructuredLLM, settings: Settings):
    fast, answer_effort = settings.llm_effort_fast, settings.llm_effort_answer

    def visit(state: AgentState, name: str) -> list[str]:
        return [*state.get("trace", []), name]

    # ---- nodes ---------------------------------------------------------
    def route(state: AgentState) -> AgentState:
        decision = llm.structured(system=ROUTER_SYSTEM, user=state["question"], schema=RouteDecision, effort=fast)
        r = decision.route if decision else "knowledge"
        return {"route": r, "query": state["question"], "rewrites": 0, "trace": visit(state, "route")}

    def smalltalk(state: AgentState) -> AgentState:
        return {"answer": SMALLTALK_REPLY, "citations": [], "outcome": "smalltalk", "trace": visit(state, "smalltalk")}

    def retrieve(state: AgentState) -> AgentState:
        hits = service.search(state["principal"], state["query"], top_k=settings.top_k)
        if not hits or hits[0].score < settings.min_top_score:
            hits = []
        else:
            hits = [h for h in hits if h.score >= settings.min_hit_score]
        return {"hits": hits, "trace": visit(state, "retrieve")}

    def grade(state: AgentState) -> AgentState:
        hits = state.get("hits", [])
        if not hits:
            return {"relevant": [], "grade_note": "no relevant excerpts retrieved", "trace": visit(state, "grade")}
        excerpts = _excerpts(hits)
        user = f"Question: {state['question']}\n\n{render_documents(excerpts)}"
        decision = llm.structured(system=GRADER_SYSTEM, user=user, schema=GradeDecision, effort=fast)
        if decision is None or not decision.sufficient:
            note = decision.missing if decision else "grader unavailable"
            return {"relevant": [], "grade_note": note, "trace": visit(state, "grade")}
        by_id = dict(excerpts)
        keep = {sid for sid in decision.relevant_ids if sid in by_id}
        relevant = [h for (sid, _), h in zip(excerpts, hits) if sid in keep]
        return {"relevant": relevant, "grade_note": "", "trace": visit(state, "grade")}

    def rewrite(state: AgentState) -> AgentState:
        user = f"Question: {state['question']}\nPrevious search query: {state['query']}\nWhat was missing: {state.get('grade_note', '')}"
        out = llm.structured(system=REWRITE_SYSTEM, user=user, schema=RewrittenQuery, effort=fast)
        q = out.query.strip() if out and out.query.strip() else state["question"]
        return {"query": q, "rewrites": state.get("rewrites", 0) + 1, "trace": visit(state, "rewrite")}

    def generate(state: AgentState) -> AgentState:
        excerpts = _excerpts(state["relevant"])
        user = f"Question: {state['question']}\n\n{render_documents(excerpts)}"
        draft = llm.structured(system=GENERATOR_SYSTEM, user=user, schema=DraftAnswer, effort=answer_effort)
        if draft is None or not draft.answerable or not draft.answer.strip():
            return {"answer": "", "citations": [], "trace": visit(state, "generate")}
        by_id = dict(excerpts)
        cited, seen = [], set()
        for sid in draft.citations:
            chunk = by_id.get(sid.strip())
            if chunk is None:
                # A citation that points at nothing we provided: treat the whole answer as unsupported.
                return {"answer": "", "citations": [], "trace": visit(state, "generate")}
            key = (chunk.doc_id, chunk.section_id)
            if key not in seen:
                seen.add(key)
                cited.append(_citation(chunk))
        return {"answer": draft.answer.strip(), "citations": cited, "trace": visit(state, "generate")}

    def validate(state: AgentState) -> AgentState:
        # Code-level check: an answer must exist and be backed by at least one excerpt we retrieved.
        ok = bool(state.get("answer")) and bool(state.get("citations"))
        trace = visit(state, "validate")
        if not ok:
            return {"answer": "", "citations": [], "trace": trace}
        sources = "; ".join(format_citation(c) for c in state["citations"])
        return {"answer": f"{state['answer']}\n\nSources: {sources}", "outcome": "answered", "trace": trace}

    def refuse(state: AgentState) -> AgentState:
        return {"answer": REFUSAL, "citations": [], "outcome": "refused", "trace": visit(state, "refuse")}

    # ---- edges ---------------------------------------------------------
    def after_route(state: AgentState) -> str:
        return "smalltalk" if state["route"] == "smalltalk" else "retrieve"

    def after_grade(state: AgentState) -> str:
        if state.get("relevant"):
            return "generate"
        if state.get("rewrites", 0) < MAX_REWRITES:
            return "rewrite"
        return "refuse"

    def after_validate(state: AgentState) -> str:
        return "done" if state.get("outcome") == "answered" else "refuse"

    g = StateGraph(AgentState)
    for name, fn in [("route", route), ("smalltalk", smalltalk), ("retrieve", retrieve), ("grade", grade),
                     ("rewrite", rewrite), ("generate", generate), ("validate", validate), ("refuse", refuse)]:
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route, {"smalltalk": "smalltalk", "retrieve": "retrieve"})
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "validate")
    g.add_conditional_edges("validate", after_validate, {"done": END, "refuse": "refuse"})
    g.add_edge("refuse", END)
    g.add_edge("smalltalk", END)
    return g.compile()


class Agent:
    def __init__(self, service: KnowledgeService, llm: StructuredLLM, settings: Settings):
        self.graph = build_graph(service, llm, settings)

    def ask(self, principal: Principal, question: str) -> AskResult:
        final = self.graph.invoke({"question": question, "principal": principal, "trace": []})
        return AskResult(
            answer=final.get("answer") or REFUSAL,
            citations=final.get("citations", []),
            outcome=final.get("outcome", "refused"),
            trace=final.get("trace", []),
        )
