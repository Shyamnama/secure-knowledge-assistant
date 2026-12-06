"""Agent graph behaviour with a stub LLM: routing, rewrite-once, citation validation, refusal."""

import pytest

from app.agent.graph import Agent
from app.agent.prompts import REFUSAL, SMALLTALK_REPLY
from app.audit import AuditLogger, scrub
from tests.conftest import StubLLM


def test_answer_has_citation_and_sources_line(service, settings, P):
    llm = StubLLM()
    res = Agent(service, llm, settings).ask(P("hr"), "How many days of annual leave do employees get?")
    assert res.outcome == "answered"
    assert res.citations[0]["doc_id"] == "hr-leave-policy" and res.citations[0]["section_id"] == "annual-leave"
    assert "Sources: Leave Policy (v2.0) › Annual Leave" in res.answer
    assert res.trace == ["route", "retrieve", "grade", "generate", "validate"]


def test_no_relevant_hits_rewrites_once_then_refuses_without_grader_calls(service, settings, P):
    llm = StubLLM()
    res = Agent(service, llm, settings).ask(P("finance"), "What is the salary range for Band C?")
    assert res.answer == REFUSAL and res.citations == [] and res.outcome == "refused"
    assert res.trace == ["route", "retrieve", "grade", "rewrite", "retrieve", "grade", "refuse"]
    assert [s for s, _ in llm.prompts] == ["RouteDecision", "RewrittenQuery"]


def test_grader_says_insufficient_leads_to_refusal(service, settings, P):
    res = Agent(service, StubLLM(sufficient=False), settings).ask(P("general"), "How many days of annual leave do employees get?")
    assert res.answer == REFUSAL and res.trace.count("rewrite") == 1


def test_hallucinated_citation_is_rejected(service, settings, P):
    res = Agent(service, StubLLM(cite=["S9"]), settings).ask(P("general"), "What are the office hours?")
    assert res.answer == REFUSAL and res.citations == []


def test_answer_without_citations_is_rejected(service, settings, P):
    res = Agent(service, StubLLM(cite=[]), settings).ask(P("general"), "What are the office hours?")
    assert res.answer == REFUSAL


def test_smalltalk_route(service, settings, P):
    res = Agent(service, StubLLM(route="smalltalk"), settings).ask(P("general"), "hello!")
    assert res.answer == SMALLTALK_REPLY and res.outcome == "smalltalk"


def test_principal_is_never_in_prompts(service, settings, P):
    llm = StubLLM()
    Agent(service, llm, settings).ask(P("finance"), "Who must approve a 7,500 USD purchase?")
    text = llm.all_text()
    assert "finance_key" not in text and "Principal" not in text


def test_audit_scrubs_keys_and_rejects_content_fields(tmp_path):
    a = AuditLogger(tmp_path / "a.jsonl")
    e = a.record(request_id="r", key_id="k", team="hr", channel="api", tool="ask",
                 query="my key is ska_demo_hr_Vb3kq9TzR1xw and sk-ant-abc123456789", outcome="refused")
    assert "ska_demo" not in e["query"] and "sk-ant-abc" not in e["query"]
    with pytest.raises(ValueError):
        a.record(text="restricted chunk text")
    assert scrub("x" * 600).endswith("…")
