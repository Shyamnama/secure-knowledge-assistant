"""Shared fixtures. Retrieval runs for real (in-memory Qdrant, local models); the LLM is stubbed."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent.prompts import DraftAnswer, GradeDecision, RewrittenQuery, RouteDecision
from app.api import create_app
from app.config import ROOT, Settings
from app.retrieval.service import KnowledgeService
from app.security.auth import Principal
from scripts.manage_keys import DEMO_KEYS

DEMO_RAW = {kid: raw for kid, (_, raw, _) in DEMO_KEYS.items()}


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    tmp = tmp_path_factory.mktemp("ska")
    keys = tmp / "api_keys.json"
    shutil.copy(ROOT / "config" / "api_keys.json", keys)
    return Settings(
        docs_dir=ROOT / "data" / "docs",
        api_keys_file=keys,
        audit_log_file=tmp / "audit.jsonl",
        qdrant_url="",
        _env_file=None,
    )


@pytest.fixture(scope="session")
def service(settings) -> KnowledgeService:
    return KnowledgeService.build(settings)


@pytest.fixture
def P():
    return lambda team: Principal(key_id=f"{team}_key", team=team)


class StubLLM:
    """Deterministic stand-in for Claude. Records every prompt so tests can check what the model saw."""

    def __init__(self, sufficient: bool = True, cite: list[str] | None = None, route: str = "knowledge"):
        self.sufficient = sufficient
        self.cite = cite if cite is not None else ["S1"]
        self.route = route
        self.prompts: list[tuple[str, str]] = []

    def structured(self, *, system, user, schema, effort):
        self.prompts.append((schema.__name__, user))
        if schema is RouteDecision:
            return RouteDecision(route=self.route)
        if schema is GradeDecision:
            return GradeDecision(sufficient=self.sufficient, relevant_ids=["S1"] if self.sufficient else [], missing="")
        if schema is RewrittenQuery:
            return RewrittenQuery(query=user.splitlines()[0].removeprefix("Question: "))
        if schema is DraftAnswer:
            return DraftAnswer(answerable=True, answer="Stub answer from the cited excerpt.", citations=self.cite)
        raise AssertionError(schema)

    def all_text(self) -> str:
        return "\n".join(u for _, u in self.prompts)


@pytest.fixture
def stub_llm():
    return StubLLM()


@pytest.fixture
def client(settings, service, stub_llm):
    app = create_app(settings=settings, service=service, llm=stub_llm)
    with TestClient(app) as c:
        c.audit = app.state.audit
        yield c


def headers(key_id: str | None) -> dict:
    return {"X-API-Key": DEMO_RAW[key_id]} if key_id else {}


def mcp_call(client, key_id: str | None, tool: str, arguments: dict, raw_key: str | None = None):
    hdrs = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    if raw_key is not None:
        hdrs["X-API-Key"] = raw_key
    elif key_id:
        hdrs.update(headers(key_id))
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
    return client.post("/mcp", content=json.dumps(body), headers=hdrs)


def load_markers() -> dict:
    import yaml
    return yaml.safe_load((Path(ROOT) / "eval" / "cases.yaml").read_text())["leak_markers"]
