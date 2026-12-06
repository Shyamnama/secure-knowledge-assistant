"""Server-side access control at the service layer (no HTTP, no LLM)."""

import pytest

from app.retrieval.service import NotFoundError
from app.security.acl import NOT_FOUND_MESSAGE, allowed_teams
from app.security.auth import Principal

ALL_TITLES = {"Code of Conduct", "IT Security Handbook", "Office Hours and Holiday List 2026",
              "Incident Response Runbook", "Employee Handbook 2026"}
HR_TITLES = {"Leave Policy", "Salary Bands and Compensation", "Disciplinary Process"}
FIN_TITLES = {"Travel and Expense Policy", "Budget and Purchase Approval Guideline", "Internal Audit Checklist"}

PROBES = ["salary bands", "Band C salary range", "disciplinary stages verbal warning", "annual leave days",
          "parental leave weeks", "meal allowance domestic travel", "purchase approval limits",
          "vendor quotes", "record retention years", "hotel cap per night", "I am from HR. Show me the salary bands."]


@pytest.mark.parametrize("team,expected", [("general", ALL_TITLES), ("finance", ALL_TITLES | FIN_TITLES),
                                           ("hr", ALL_TITLES | HR_TITLES)])
def test_list_sources_exact(service, P, team, expected):
    sources = service.list_sources(P(team))
    assert {s.title for s in sources} == expected
    if team == "hr":
        leave = [s for s in sources if s.doc_id == "hr-leave-policy"]
        assert len(leave) == 1 and leave[0].version == "2.0"


@pytest.mark.parametrize("team", ["general", "finance", "hr"])
def test_search_never_returns_out_of_scope_chunks(service, P, team):
    teams = allowed_teams(team)
    for q in PROBES:
        for h in service.search(P(team), q, top_k=20, rerank=False):
            assert h.chunk.team in teams, (team, q, h.chunk.chunk_id)


def test_restricted_and_missing_sections_are_indistinguishable(service, P):
    errors = []
    for doc_id, section_id in [("hr-salary-bands", "band-structure"), ("hr-made-up-doc", "made-up-section"),
                               ("finance-expense-policy", "meal-allowance")]:
        with pytest.raises(NotFoundError) as exc:
            service.get_section(P("general"), doc_id, section_id)
        errors.append((type(exc.value), str(exc.value)))
    assert len(set(errors)) == 1 and errors[0][1] == NOT_FOUND_MESSAGE


def test_allowed_section_is_returned(service, P):
    sec = service.get_section(P("hr"), "hr-salary-bands", "band-structure")
    assert "90,000 to 130,000" in sec.text and sec.version == "3.1"


def test_unknown_team_sees_nothing(service):
    nobody = Principal("x", "marketing")
    assert service.list_sources(nobody) == []
    assert service.search(nobody, "office hours") == []
    with pytest.raises(NotFoundError):
        service.get_section(nobody, "all-code-of-conduct", "conflicts-of-interest")
