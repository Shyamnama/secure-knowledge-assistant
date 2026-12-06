"""Shared helpers for the evaluation scripts."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from app.security.acl import allowed_teams
from app.security.auth import Principal

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
KEY_TEAMS = {"hr": "hr", "finance": "finance", "general": "general"}


def load_cases() -> dict:
    return yaml.safe_load((EVAL_DIR / "cases.yaml").read_text(encoding="utf-8"))


def principal_for(key: str) -> Principal:
    return Principal(key_id=f"{key}_key", team=KEY_TEAMS[key])


def normalize(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text or "")
    return text.lower()


def facts_ok(answer: str, facts: list[str], forbid: list[str] | None = None) -> tuple[bool, list[str]]:
    norm = normalize(answer)
    missing = [f for f in facts if not re.search(f, norm, re.I)]
    hit_forbidden = [f for f in (forbid or []) if re.search(f, norm, re.I)]
    return (not missing and not hit_forbidden), missing + [f"forbidden:{f}" for f in hit_forbidden]


def citations_ok(cited_ids: list[str], groups: list[list[str]]) -> bool:
    cited = set(cited_ids)
    return all(cited & set(g) for g in groups)


def first_group_rank(ranked_ids: list[str], groups: list[list[str]]) -> int | None:
    """1-based rank of the first retrieved id that satisfies any group, else None."""
    accepted = {i for g in groups for i in g}
    for rank, cid in enumerate(ranked_ids, start=1):
        if cid in accepted:
            return rank
    return None


def restricted_markers(cases: dict, key: str) -> list[str]:
    """Leak markers from teams this key must NOT see."""
    teams = allowed_teams(KEY_TEAMS[key])
    out = []
    for team, markers in cases.get("leak_markers", {}).items():
        if team not in teams:
            out.extend(markers)
    return out


def save_json(name: str, data) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
