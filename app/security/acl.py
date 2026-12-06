"""Access policy: which document teams each caller team may see.

This mapping is the single source of truth for visibility. It is enforced in server code
(KnowledgeService and the vector-store filter), never by an LLM prompt.
"""

from __future__ import annotations

VISIBILITY: dict[str, frozenset[str]] = {
    "hr": frozenset({"hr", "all"}),
    "finance": frozenset({"finance", "all"}),
    "general": frozenset({"all"}),
}

# Fixed message for anything the caller cannot see, whether it is restricted or does not exist.
NOT_FOUND_MESSAGE = "No matching document or section was found."


def allowed_teams(caller_team: str) -> frozenset[str]:
    """Document teams visible to a caller team. Unknown teams see nothing."""
    return VISIBILITY.get(caller_team, frozenset())


def can_see(caller_team: str, doc_team: str) -> bool:
    return doc_team in allowed_teams(caller_team)


def scope_name(caller_team: str) -> str:
    """Name of the BM25 index a caller uses (one index per distinct visibility set)."""
    return caller_team if caller_team in VISIBILITY else "none"
