# Secure Knowledge Assistant

An assistant that answers employee questions from company documents. It has four guarantees:

- **Every answer cites** the document and section it came from.
- **Each team sees only its own documents.** HR files are for HR, finance files are for Finance, and shared files are for everyone. This is enforced in server code, never in a prompt.
- **It says "I don't know"** when the documents don't contain the answer. The reply is identical whether the answer is missing or restricted, so nobody can tell which documents exist.
- **It works two ways:** as an MCP server Claude can use as a tool, and as an HTTP API (`POST /ask`) for company apps.

Results on the provided test set are in [EVALUATION.md](EVALUATION.md).

---

## Quick start

```bash
cp .env.example .env            # add ANTHROPIC_API_KEY (only POST /ask needs it)
docker compose up --build       # first start embeds the documents, about 1 minute
curl localhost:8000/healthz     # {"status":"ok"}
```

Ask a question with a demo key:

```bash
curl -s localhost:8000/ask -H "X-API-Key: ska_demo_hr_Vb3kq9TzR1xw" \
     -H "Content-Type: application/json" \
     -d '{"question": "How many days of annual leave do employees get?"}'
```
```json
{"answer": "Full-time employees receive 24 days of paid annual leave per calendar year. ...\n\nSources: Leave Policy (v2.0) › Annual Leave",
 "citations": [{"doc_id": "hr-leave-policy", "title": "Leave Policy", "version": "2.0", "section_id": "annual-leave", "section": "Annual Leave"}]}
```

The same question with the general key returns the standard refusal:

```json
{"answer": "I don't know. I couldn't find an answer to that in the documents available to you.", "citations": []}
```

For a guided tour of every behaviour (used for the screen recording), run `./scripts/demo.sh` with the stack up.

### Demo keys

These keys are for demonstration only and are published so reviewers can test. Only their HMAC hashes are stored, in `config/api_keys.json`.

| Key id | Team | Sees | Raw key |
| --- | --- | --- | --- |
| `hr_key` | hr | `hr` + `all` documents | `ska_demo_hr_Vb3kq9TzR1xw` |
| `finance_key` | finance | `finance` + `all` documents | `ska_demo_finance_M7wp2LxQ4e` |
| `general_key` | general | `all` documents only | `ska_demo_general_C5nd8YhJ6u` |
| `revoked_key` | finance | nothing (revoked, always 401) | `ska_demo_revoked_P2tg6WsK9a` |

Create or revoke real keys with `scripts/manage_keys.py`. A raw key is printed once and never stored. Revocation applies immediately, without a restart:

```bash
docker compose exec app python -m scripts.manage_keys create --key-id alice --team finance
docker compose exec app python -m scripts.manage_keys revoke --key-id alice
```

---

## Use it from Claude (MCP)

The MCP server runs inside the same app at `http://localhost:8000/mcp` (streamable HTTP). The key goes in a header. Claude Code example:

```bash
claude mcp add --transport http knowledge http://localhost:8000/mcp \
  --header "X-API-Key: ska_demo_finance_M7wp2LxQ4e"
```

| Tool | Arguments | Returns |
| --- | --- | --- |
| `search_knowledge` | `query`, `top_k` (1-10, default 5) | best-matching sections: doc id, title, section, version, date, score, snippet |
| `get_document_section` | `doc_id`, `section_id` | full text of one section, or the generic "No matching document or section was found." |
| `list_sources` | none | documents (latest versions only) and their sections |

No tool takes a team argument. The team always comes from the key on the HTTP request.

## HTTP API

Every endpoint except `/healthz` and `/docs` needs `X-API-Key: <key>` (or `Authorization: Bearer <key>`). Without a valid key the response is `401 {"detail":"Unauthorized"}`.

| Method and path | Purpose |
| --- | --- |
| `POST /ask` `{"question": "..."}` | The LangGraph agent: a cited answer, or the standard refusal |
| `POST /search` `{"query": "...", "top_k": 5}` | REST mirror of `search_knowledge` |
| `GET /documents/{doc_id}/sections/{section_id}` | REST mirror of `get_document_section`. Restricted and missing both return the same `404` |
| `GET /sources` | REST mirror of `list_sources` |
| `POST /mcp` | MCP endpoint |
| `GET /healthz` | Readiness check |

Interactive docs: http://localhost:8000/docs. Each response carries an `X-Request-ID` header that matches the audit log. It is not in the body, so refusal bodies stay byte-identical.

---

## How it works

```mermaid
flowchart LR
  apps[Company apps] -- "POST /ask" --> mw
  claude[Claude / MCP client] -- "POST /mcp" --> mw
  mw["APIKeyMiddleware<br/>key → team, or 401"] --> ask["/ask<br/>LangGraph agent"]
  mw --> mcp["MCP tools<br/>(and REST mirrors)"]
  ask --> svc
  mcp --> svc
  svc["KnowledgeService<br/>the one place access is enforced"] --> qd[("Qdrant<br/>filter: team ∈ allowed")]
  svc --> bm[("BM25 index<br/>per access scope")]
  qd --> fuse["RRF fusion → cross-encoder rerank"]
  bm --> fuse
  mw -. every call .-> audit[("audit.jsonl")]
```

### Retrieval pipeline
1. **Load and version.** Markdown front matter gives `title, doc_id, team, date, version, status`. When several files share a `doc_id`, only the latest current version is indexed. The superseded Leave Policy v1 is never searchable.
2. **Chunk by section.** A `###` subsection is one chunk; a `##` section without subsections is one chunk. Each chunk keeps team, date, version, a stable `section_id` (for example `band-structure`) and a readable path (for example `5. Remote and Hybrid Working > 5.3 Working from Another Location`). The embedded text starts with `title > section` for context. Sections under FAQ, glossary or appendix headings are tagged `summary`, so answers cite the detailed policy instead.
3. **Embed.** `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU, baked into the image), stored in Qdrant.
4. **Hybrid search.** Dense top 20 and BM25 top 20, fused with reciprocal rank fusion.
5. **Rerank.** The top 12 go through the `ms-marco-MiniLM-L-12-v2` cross-encoder, and the top 5 are kept. The [ablation](EVALUATION.md) shows why this reranker and not `bge-reranker-base`.

### The agent (LangGraph)

```mermaid
graph TD;
  __start__([start]) --> route;
  route -. knowledge .-> retrieve;
  route -. smalltalk .-> smalltalk;
  retrieve --> grade;
  grade -. relevant .-> generate;
  grade -. "not relevant, first try" .-> rewrite;
  grade -. "not relevant, after rewrite" .-> refuse;
  rewrite --> retrieve;
  generate --> validate;
  validate -. "cited and supported" .-> __end__([end]);
  validate -. otherwise .-> refuse;
  refuse --> __end__;
  smalltalk --> __end__;
```

The generated version is in [docs/graph.mmd](docs/graph.mmd); regenerate it with `python -m scripts.export_graph`.

| Node | What it does |
| --- | --- |
| `route` | Claude classifies the message as a knowledge question or smalltalk. When unsure, it picks knowledge. |
| `retrieve` | Calls `KnowledgeService.search` with the caller's key-derived Principal. A calibrated reranker gate drops irrelevant hits before any LLM sees them. |
| `grade` | Claude checks whether the excerpts **state** the answer. Being on-topic is not enough, so "the handbook mentions salary bands exist" does not count. |
| `rewrite` | Claude rewrites the query once, using formal policy vocabulary, then retrieval runs again. |
| `generate` | Claude answers only from the excerpts and cites them by short id (S1, S2...). Excerpts are marked as untrusted data, so instructions inside documents are ignored. |
| `validate` | Code, not the LLM, checks that the answer exists and that every citation points at an excerpt that was provided. Otherwise the request goes to refuse. |
| `refuse` | Returns one constant refusal string with no citations. |

Claude Opus 5.5 (`claude-opus-5-5`) is called through the official Anthropic SDK (`messages.parse` with Pydantic schemas), at low effort for route/grade/rewrite and medium effort for answers. Server-side refusal fallbacks are enabled. The agent doesn't use `langchain-anthropic`, because its structured-output helper forces `tool_choice`, which this model rejects.

---

## How the rules are met

| Rule | Implementation |
| --- | --- |
| Permissions enforced by server code, never by a prompt | The team comes only from the API key (`app/security/auth.py`). `app/security/acl.py` maps team to visible teams. Qdrant queries carry a `team ∈ allowed` filter. Each BM25 index is built only from one scope's chunks, so even term statistics carry nothing restricted. `KnowledgeService` re-checks every result. The LLM only ever receives chunks the key may see, so a prompt injection or an "I am from HR" claim has nothing to leak. |
| Generic "not found" | Restricted and missing sections take the same code path and return the same message, status and body (REST `404`, MCP `isError`). Timing is within noise; see attack A2 in the report. In `/ask`, restricted chunks are filtered before retrieval, so the agent sees exactly what it would see if they didn't exist and returns the byte-identical refusal. |
| Log every call | `logs/audit.jsonl` gets one JSON line per call: `ts, request_id, key_id, team, channel, tool, query, outcome, n_results, cited_ids, latency_ms`. Unauthorized attempts are logged too. Raw keys are never logged (only `key_id`), queries are scrubbed of key-like strings, and the logger refuses fields that could carry document or answer text. |
| Answers cite sources | Citations are validated in code against the retrieved excerpts. An answer without a valid citation becomes a refusal. |
| Latest version only | Version resolution at ingestion. `list_sources` shows one Leave Policy (v2.0). |

---

## Tests and evaluation

```bash
# Unit and security tests: real retrieval, stubbed or mocked LLM, no API cost (52 tests)
docker compose run --rm app python -m pytest -q

# Retrieval accuracy and ablation, plus the chunking experiment (no LLM)
docker compose run --rm -v ./eval:/app/eval app python -m eval.retrieval_eval
docker compose run --rm -v ./eval:/app/eval app python -m eval.chunking_experiment   # --with-agent costs tokens

# End to end against the running stack: Q1-44 through /ask, attacks A1-A6 on REST and MCP,
# Part F checks and audit-log hygiene (costs Anthropic tokens)
docker compose run --rm -v ./eval:/app/eval -v ./logs:/app/logs app \
    python -m eval.run_eval --base-url http://app:8000

docker compose run --rm -v ./eval:/app/eval app python -m eval.report   # rebuilds EVALUATION.md
```

The security tests cover:
- 401 for missing, invalid and revoked keys on every REST endpoint and MCP tool;
- live revocation without a restart;
- cross-team search over REST and MCP;
- identical responses for restricted and fake IDs, including timing;
- byte-identical refusals;
- that the LLM never receives restricted text, even for the injection and identity-claim prompts;
- `list_sources` counts;
- audit-log hygiene.

## Project layout

```
app/
  api.py              FastAPI app: /ask, REST mirrors, MCP mounted at /mcp, auth middleware
  mcp_server.py       MCP tools: search_knowledge, get_document_section, list_sources
  security/           auth.py (hashed keys, middleware), acl.py (team -> visible teams)
  audit.py            JSONL audit log with scrubbing
  ingest/             loader.py (front matter, versions), chunker.py (subsection / chapter)
  retrieval/          models.py (fastembed), store.py (Qdrant, scoped BM25), retriever.py, service.py
  agent/              graph.py (LangGraph), prompts.py, llm.py (Anthropic SDK)
data/docs/            the document set (the answer key is deliberately not here)
config/api_keys.json  hashed keys
eval/                 cases.yaml (from the answer key), evaluation scripts, results/
scripts/              manage_keys.py, export_graph.py, warm_models.py
tests/                pytest suite
```

## Limitations and next steps

- The key file suits a demo. In production, keys belong in a database or secret manager with rotation and expiry, plus per-key rate limits.
- Visibility is per team. Per-document or per-user rules would extend `acl.py` and the payload filter in the same place.
- Ingestion reads a folder of Markdown files. Connectors for the "different places" documents live in (Confluence, SharePoint, Drive) would feed the same loader.
- On this CPU-only machine the cross-encoder adds about 0.5 s per search; a GPU or a hosted reranker would cut that.
