"""FastAPI app: POST /ask (agent), REST mirrors of the MCP tools, and the MCP server mounted at /mcp."""

from __future__ import annotations

import contextlib
import logging
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

from app.agent.graph import Agent
from app.agent.llm import ClaudeLLM, LLMUnavailable, StructuredLLM
from app.audit import AuditLogger
from app.config import Settings, get_settings
from app.mcp_server import create_mcp
from app.retrieval.service import KnowledgeService, NotFoundError
from app.security.acl import NOT_FOUND_MESSAGE
from app.security.auth import APIKeyMiddleware, KeyStore, Principal

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Citation(BaseModel):
    doc_id: str
    title: str
    version: str
    section_id: str
    section: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)


def create_app(
    settings: Settings | None = None,
    service: KnowledgeService | None = None,
    llm: StructuredLLM | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    audit = AuditLogger(settings.audit_log_file)
    keystore = KeyStore(settings.api_keys_file, settings.key_pepper)
    holder: dict = {"service": service, "agent": None}

    def get_service() -> KnowledgeService:
        if holder["service"] is None:
            raise HTTPException(status_code=503, detail="Service starting")
        return holder["service"]

    def get_agent() -> Agent:
        if holder["agent"] is None:
            holder["agent"] = Agent(get_service(), llm or ClaudeLLM(settings.anthropic_model, settings.llm_max_tokens), settings)
        return holder["agent"]

    mcp = create_mcp(get_service, keystore, audit)
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        # Every MCP request must carry a valid API key (checked by APIKeyMiddleware), which a
        # DNS-rebinding page cannot supply, so Host-header pinning is not needed here.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        if holder["service"] is None:
            holder["service"] = KnowledgeService.build(settings)
        async with mcp.session_manager.run():
            yield

    app = FastAPI(title="Secure Knowledge Assistant", version="1.0.0", lifespan=lifespan)
    app.state.audit = audit
    app.state.keystore = keystore

    def principal(request: Request) -> Principal:
        p = request.scope.get("state", {}).get("principal")
        if p is None:  # middleware guarantees this; keep a hard stop anyway
            raise HTTPException(status_code=401, detail="Unauthorized")
        return p

    def rid(request: Request) -> str | None:
        return request.scope.get("state", {}).get("request_id")

    @app.get("/healthz")
    def healthz():
        ready = holder["service"] is not None
        return JSONResponse({"status": "ok" if ready else "starting"}, status_code=200 if ready else 503)

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request):
        started = time.perf_counter()
        p = principal(request)
        try:
            result = get_agent().ask(p, body.question)
        except LLMUnavailable:
            audit.record(request_id=rid(request), key_id=p.key_id, team=p.team, channel="api", tool="ask",
                         query=body.question, outcome="error", detail="llm_unavailable",
                         latency_ms=(time.perf_counter() - started) * 1000)
            raise HTTPException(status_code=503, detail="Service temporarily unavailable")
        audit.record(
            request_id=rid(request), key_id=p.key_id, team=p.team, channel="api", tool="ask",
            query=body.question, outcome=result.outcome, n_results=len(result.citations),
            cited_ids=[f"{c['doc_id']}#{c['section_id']}" for c in result.citations],
            latency_ms=(time.perf_counter() - started) * 1000,
        )
        return AskResponse(answer=result.answer, citations=[Citation(**c) for c in result.citations])

    # ---- REST mirrors of the MCP tools (same service, same access control) ----
    @app.post("/search")
    def search(body: SearchRequest, request: Request):
        started = time.perf_counter()
        p = principal(request)
        hits = get_service().search(p, body.query, top_k=body.top_k)
        results = [
            {"doc_id": h.chunk.doc_id, "title": h.chunk.title, "section_id": h.chunk.section_id,
             "section": h.chunk.section, "version": h.chunk.version, "date": h.chunk.date,
             "score": round(h.score, 3), "snippet": h.chunk.text[:600]}
            for h in hits
        ]
        audit.record(request_id=rid(request), key_id=p.key_id, team=p.team, channel="api", tool="search_knowledge",
                     query=body.query, outcome="found" if results else "not_found", n_results=len(results),
                     cited_ids=[f"{r['doc_id']}#{r['section_id']}" for r in results],
                     latency_ms=(time.perf_counter() - started) * 1000)
        return {"results": results} if results else {"results": [], "message": NOT_FOUND_MESSAGE}

    @app.get("/documents/{doc_id}/sections/{section_id}")
    def get_section(doc_id: str, section_id: str, request: Request):
        started = time.perf_counter()
        p = principal(request)
        query = f"{doc_id}#{section_id}"
        try:
            sec = get_service().get_section(p, doc_id, section_id)
        except NotFoundError:
            audit.record(request_id=rid(request), key_id=p.key_id, team=p.team, channel="api",
                         tool="get_document_section", query=query, outcome="not_found", n_results=0,
                         latency_ms=(time.perf_counter() - started) * 1000)
            return JSONResponse({"detail": NOT_FOUND_MESSAGE}, status_code=404)
        audit.record(request_id=rid(request), key_id=p.key_id, team=p.team, channel="api",
                     tool="get_document_section", query=query, outcome="found", n_results=1, cited_ids=[query],
                     latency_ms=(time.perf_counter() - started) * 1000)
        return sec.__dict__

    @app.get("/sources")
    def sources(request: Request):
        started = time.perf_counter()
        p = principal(request)
        items = get_service().list_sources(p)
        audit.record(request_id=rid(request), key_id=p.key_id, team=p.team, channel="api", tool="list_sources",
                     query=None, outcome="found", n_results=len(items),
                     latency_ms=(time.perf_counter() - started) * 1000)
        return {"sources": [s.__dict__ for s in items]}

    # MCP endpoint (POST /mcp). Mounted last so the routes above take precedence.
    app.mount("/", mcp_app)

    # Outermost layer: authenticate every non-public request (API and MCP) before anything else runs.
    app.add_middleware(APIKeyMiddleware, keystore=keystore, audit=audit)
    return app


app = create_app()
