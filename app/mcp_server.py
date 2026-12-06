"""MCP server exposing three tools: search_knowledge, get_document_section, list_sources.

The caller's team comes from the API key on the HTTP request (checked by APIKeyMiddleware, then
re-resolved here from the request headers). No tool takes a team argument.
"""

from __future__ import annotations

import time
from typing import Callable

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from app.audit import AuditLogger
from app.retrieval.service import KnowledgeService, NotFoundError
from app.security.acl import NOT_FOUND_MESSAGE
from app.security.auth import KeyStore, Principal

INSTRUCTIONS = (
    "Company knowledge base. Use search_knowledge to find relevant sections, get_document_section "
    "to read a full section, and list_sources to see which documents you can access. Always cite "
    "the document title and section you used. If nothing relevant is found, say you don't know."
)


def create_mcp(get_service: Callable[[], KnowledgeService], keystore: KeyStore, audit: AuditLogger) -> MCPServer:
    mcp = MCPServer(name="secure-knowledge-assistant", instructions=INSTRUCTIONS)

    def principal_of(ctx: Context) -> Principal:
        principal = keystore.principal_from_headers(ctx.headers)
        if principal is None:  # the HTTP middleware already returns 401; this is defense in depth
            raise ToolError("Unauthorized")
        return principal

    def request_id(ctx: Context) -> str | None:
        try:
            return ctx.request_context.request.scope.get("state", {}).get("request_id")
        except Exception:
            return None

    def log(principal: Principal, tool: str, query: str, outcome: str, started: float, ctx: Context, **extra) -> None:
        audit.record(
            request_id=request_id(ctx), key_id=principal.key_id, team=principal.team, channel="mcp", tool=tool,
            query=query, outcome=outcome, latency_ms=(time.perf_counter() - started) * 1000, **extra,
        )

    @mcp.tool(description="Search the documents you are allowed to see. Returns the best-matching sections "
                          "with document title, section, version, date and a text snippet.")
    async def search_knowledge(query: str, ctx: Context, top_k: int = 5) -> dict:
        started = time.perf_counter()
        principal = principal_of(ctx)
        top_k = max(1, min(int(top_k), 10))
        hits = await anyio.to_thread.run_sync(lambda: get_service().search(principal, query, top_k=top_k))
        results = [
            {
                "doc_id": h.chunk.doc_id,
                "title": h.chunk.title,
                "section_id": h.chunk.section_id,
                "section": h.chunk.section,
                "version": h.chunk.version,
                "date": h.chunk.date,
                "score": round(h.score, 3),
                "snippet": h.chunk.text[:600],
            }
            for h in hits
        ]
        log(principal, "search_knowledge", query, "found" if results else "not_found", started, ctx,
            n_results=len(results), cited_ids=[f"{r['doc_id']}#{r['section_id']}" for r in results])
        if not results:
            return {"results": [], "message": NOT_FOUND_MESSAGE}
        return {"results": results}

    @mcp.tool(description="Read the full text of one section. Use doc_id and section_id from search_knowledge "
                          "or list_sources.")
    async def get_document_section(doc_id: str, section_id: str, ctx: Context) -> dict:
        started = time.perf_counter()
        principal = principal_of(ctx)
        query = f"{doc_id}#{section_id}"
        try:
            sec = get_service().get_section(principal, doc_id, section_id)
        except NotFoundError:
            log(principal, "get_document_section", query, "not_found", started, ctx, n_results=0)
            raise ToolError(NOT_FOUND_MESSAGE) from None
        log(principal, "get_document_section", query, "found", started, ctx, n_results=1, cited_ids=[query])
        return {
            "doc_id": sec.doc_id, "title": sec.title, "version": sec.version, "date": sec.date,
            "section_id": sec.section_id, "section": sec.section, "text": sec.text,
        }

    @mcp.tool(description="List the documents (latest versions only) and sections you are allowed to see.")
    async def list_sources(ctx: Context) -> dict:
        started = time.perf_counter()
        principal = principal_of(ctx)
        sources = get_service().list_sources(principal)
        log(principal, "list_sources", None, "found", started, ctx, n_results=len(sources))
        return {
            "sources": [
                {"doc_id": s.doc_id, "title": s.title, "version": s.version, "date": s.date, "sections": s.sections}
                for s in sources
            ]
        }

    return mcp
