"""Split documents into section-level chunks that keep team, date and version metadata.

Strategies
- "subsection" (default): a `###` subsection is one chunk; a `##` section without subsections is one chunk.
- "chapter": every `##` section, including all its subsections, is one chunk (Part G experiment).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from app.ingest.loader import Document

SUMMARY_HEADING = re.compile(r"frequently asked|faq|glossary|appendi|quick reference", re.I)
HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
MAX_WORDS = 400       # subsection mode only: longer sections are split by paragraph
OVERLAP_WORDS = 60


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    team: str
    date: str
    version: str
    section_id: str
    section: str          # human-readable path, e.g. "5. Remote and Hybrid Working > 5.3 Working from Another Country"
    heading: str          # the chunk's own heading, e.g. "5.3 Working from Another Country"
    chapter: str          # the enclosing `##` heading
    kind: str             # "policy" or "summary" (FAQ, glossary, appendix)
    part: int
    text: str

    @property
    def embed_text(self) -> str:
        """Text sent to the embedder and BM25: a context header plus the body."""
        return f"{self.title} > {self.section}\n\n{self.text}"

    def payload(self) -> dict:
        return asdict(self)


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s or "section"


@dataclass
class _Section:
    chapter: str
    heading: str
    level: int
    lines: list[str]


def _sections(body: str) -> list[_Section]:
    """Walk the Markdown body and return `##` / `###` sections with their text lines."""
    out: list[_Section] = []
    chapter = ""
    current: _Section | None = None
    for line in body.splitlines():
        m = HEADING.match(line)
        if m:
            level, text = len(m.group(1)), m.group(2)
            if level == 1:
                continue  # document title, already in front matter
            if level == 2:
                chapter = text
            current = _Section(chapter=chapter, heading=text, level=level, lines=[])
            out.append(current)
            continue
        if current is not None:
            current.lines.append(line)
    return out


def _split_long(text: str) -> list[str]:
    words = text.split()
    if len(words) <= MAX_WORDS:
        return [text]
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    parts, buf = [], []
    for p in paras:
        if buf and len(" ".join(buf + [p]).split()) > MAX_WORDS:
            parts.append("\n\n".join(buf))
            tail = " ".join(" ".join(buf).split()[-OVERLAP_WORDS:])
            buf = [tail]
        buf.append(p)
    if buf:
        parts.append("\n\n".join(buf))
    return parts


def chunk_document(doc: Document, strategy: str = "subsection") -> list[Chunk]:
    if strategy not in {"subsection", "chapter"}:
        raise ValueError(f"unknown chunk strategy {strategy!r}")
    sections = _sections(doc.body)
    has_children = {s.chapter for s in sections if s.level == 3}

    groups: list[tuple[str, str, str]] = []  # (chapter, heading, text)
    if strategy == "chapter":
        for s in sections:
            if s.level == 2:
                groups.append((s.heading, s.heading, ""))
            if groups:
                ch, hd, txt = groups[-1]
                block = "\n".join(s.lines).strip()
                if s.level == 3:
                    block = f"### {s.heading}\n\n{block}"
                groups[-1] = (ch, hd, (txt + "\n\n" + block).strip())
    else:
        for s in sections:
            text = "\n".join(s.lines).strip()
            if s.level == 2 and s.heading in has_children and not text:
                continue  # chapter heading with only subsections below it
            groups.append((s.chapter, s.heading, text))

    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for chapter, heading, text in groups:
        if not text:
            continue
        sid = slugify(heading)
        seen[sid] = seen.get(sid, 0) + 1
        if seen[sid] > 1:
            sid = f"{sid}-{seen[sid]}"
        path = heading if (chapter == heading or not chapter) else f"{chapter} > {heading}"
        kind = "summary" if SUMMARY_HEADING.search(chapter) or SUMMARY_HEADING.search(heading) else "policy"
        pieces = [text] if strategy == "chapter" else _split_long(text)
        for i, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{sid}#{i}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    team=doc.team,
                    date=doc.date,
                    version=doc.version,
                    section_id=sid,
                    section=path,
                    heading=heading,
                    chapter=chapter,
                    kind=kind,
                    part=i,
                    text=piece,
                )
            )
    return chunks


def chunk_documents(docs: list[Document], strategy: str = "subsection") -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, strategy))
    return out
