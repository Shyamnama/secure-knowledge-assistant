"""Offline checks of the Claude wrapper: request shape and response handling, via a mock HTTP transport."""

import json

import anthropic
import httpx2
import pytest

from app.agent.llm import ClaudeLLM, LLMUnavailable
from app.agent.prompts import DraftAnswer, GradeDecision


def _message(stop_reason="end_turn", text=None):
    content = [] if text is None else [{"type": "text", "text": text}]
    return {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30},
    }


def _llm(handler) -> ClaudeLLM:
    client = anthropic.Anthropic(
        api_key="test-key", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return ClaudeLLM("claude-opus-5-5", max_tokens=4000, client=client)


def test_request_shape_and_parsed_output():
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["path"] = request.url.path
        seen["beta"] = request.headers.get("anthropic-beta", "")
        seen["body"] = json.loads(request.content)
        answer = {"answerable": True, "answer": "24 days.", "citations": ["S1"]}
        return httpx2.Response(200, json=_message(text=json.dumps(answer)))

    llm = _llm(handler)
    out = llm.structured(system="sys", user="question", schema=DraftAnswer, effort="medium")

    assert isinstance(out, DraftAnswer) and out.citations == ["S1"] and out.answer == "24 days."
    body = seen["body"]
    assert seen["path"] == "/v1/messages"
    assert "server-side-fallback-2026-07-01" in seen["beta"]
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 4000
    assert body["system"] == "sys" and body["messages"] == [{"role": "user", "content": "question"}]
    assert body["fallbacks"] == "default"
    assert body["output_config"]["effort"] == "medium"
    fmt = body["output_config"]["format"]
    assert fmt["type"] == "json_schema" and set(fmt["schema"]["properties"]) == {"answerable", "answer", "citations"}
    # Parameters Claude Opus 5.5 rejects must never be sent.
    for forbidden in ("thinking", "temperature", "top_p", "top_k", "tool_choice"):
        assert forbidden not in body
    assert llm.usage == {"calls": 1, "input_tokens": 120, "output_tokens": 30}


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_refusal_and_truncation_return_none(stop_reason):
    llm = _llm(lambda r: httpx2.Response(200, json=_message(stop_reason=stop_reason, text='{"sufficient": tru')))
    assert llm.structured(system="s", user="u", schema=GradeDecision, effort="low") is None


def test_api_error_becomes_llm_unavailable():
    llm = _llm(lambda r: httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}}))
    with pytest.raises(LLMUnavailable):
        llm.structured(system="s", user="u", schema=GradeDecision, effort="low")


def test_missing_credentials_becomes_llm_unavailable(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", "/nonexistent")
    client = anthropic.Anthropic(max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(
        lambda r: httpx2.Response(500))))
    with pytest.raises(LLMUnavailable):
        ClaudeLLM("claude-opus-5-5", client=client).structured(system="s", user="u", schema=GradeDecision, effort="low")
