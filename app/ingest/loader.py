"""Load Markdown documents with YAML front matter and keep only the latest version of each doc_id."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

REQUIRED_FIELDS = ("title", "doc_id", "team", "date", "version")
VALID_TEAMS = {"hr", "finance", "all"}


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    team: str
    date: str
    version: str
    status: str
    body: str
    path: str
    meta: dict = field(default_factory=dict, hash=False, compare=False)

    @property
    def version_key(self) -> tuple[int, ...]:
        return _version_tuple(self.version)


@dataclass
class LoadResult:
    documents: list[Document]       # latest version per doc_id: the only ones indexed
    superseded: list[Document]      # older versions, kept for the manifest only
    content_hash: str               # changes whenever any indexed doc changes


def _version_tuple(v: str) -> tuple[int, ...]:
    parts = []
    for p in str(v).split("."):
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def parse_markdown(text: str, path: str = "<memory>") -> Document:
    if not text.startswith("---"):
        raise ValueError(f"{path}: missing front matter")
    _, fm, body = text.split("---", 2)
    meta = yaml.safe_load(fm) or {}
    missing = [f for f in REQUIRED_FIELDS if f not in meta]
    if missing:
        raise ValueError(f"{path}: front matter missing {missing}")
    team = str(meta["team"]).strip().lower()
    if team not in VALID_TEAMS:
        raise ValueError(f"{path}: unknown team {team!r}")
    return Document(
        doc_id=str(meta["doc_id"]).strip(),
        title=str(meta["title"]).strip(),
        team=team,
        date=str(meta["date"]),
        version=str(meta["version"]),
        status=str(meta.get("status", "current")).strip().lower(),
        body=body.strip("\n"),
        path=path,
        meta={k: str(v) for k, v in meta.items()},
    )


def _is_current(doc: Document) -> bool:
    return not doc.status.startswith("superseded")


def load_documents(docs_dir: Path) -> LoadResult:
    """Read every *.md file and resolve versions: one current document per doc_id."""
    by_id: dict[str, list[Document]] = {}
    for path in sorted(Path(docs_dir).glob("*.md")):
        doc = parse_markdown(path.read_text(encoding="utf-8"), str(path.name))
        by_id.setdefault(doc.doc_id, []).append(doc)

    latest: list[Document] = []
    superseded: list[Document] = []
    for doc_id, versions in sorted(by_id.items()):
        # Prefer documents not marked superseded, then the highest version number.
        versions.sort(key=lambda d: (_is_current(d), d.version_key), reverse=True)
        latest.append(versions[0])
        for old in versions[1:]:
            superseded.append(old)
            log.info("skipping superseded %s v%s (%s)", old.doc_id, old.version, old.path)

    h = hashlib.sha256()
    for d in latest:
        h.update(f"{d.doc_id}|{d.version}|{d.team}|".encode())
        h.update(d.body.encode())
    return LoadResult(documents=latest, superseded=superseded, content_hash=h.hexdigest()[:16])
