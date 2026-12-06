import pytest

from app.config import ROOT
from app.ingest.chunker import chunk_document, chunk_documents, slugify
from app.ingest.loader import load_documents, parse_markdown

DOCS = ROOT / "data" / "docs"


def test_only_latest_leave_policy_is_indexed():
    res = load_documents(DOCS)
    leave = [d for d in res.documents if d.doc_id == "hr-leave-policy"]
    assert len(leave) == 1 and leave[0].version == "2.0"
    assert [(d.doc_id, d.version) for d in res.superseded] == [("hr-leave-policy", "1.0")]
    assert len(res.documents) == 11


def test_superseded_text_never_reaches_chunks():
    chunks = chunk_documents(load_documents(DOCS).documents)
    leave = next(c for c in chunks if c.chunk_id == "hr-leave-policy#annual-leave#0")
    assert "24 days" in leave.text and "20 days" not in leave.text


def test_handbook_subsection_chunks_keep_metadata():
    docs = {d.doc_id: d for d in load_documents(DOCS).documents}
    chunks = chunk_document(docs["all-employee-handbook"], "subsection")
    assert len(chunks) == 196
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    c = next(c for c in chunks if c.section_id == "5-3-working-from-another-location")
    assert c.team == "all" and c.version == "4.0" and c.date == "2026-01-10"
    assert c.section == "5. Remote and Hybrid Working > 5.3 Working from Another Location"
    assert c.embed_text.startswith("Employee Handbook 2026 > 5. Remote and Hybrid Working > 5.3")
    faq = [c for c in chunks if c.chapter.startswith("26.")]
    assert faq and all(c.kind == "summary" for c in faq)


def test_chapter_strategy_keeps_whole_chapters():
    docs = {d.doc_id: d for d in load_documents(DOCS).documents}
    chunks = chunk_document(docs["all-employee-handbook"], "chapter")
    assert len(chunks) == 27
    ch5 = next(c for c in chunks if c.section_id.startswith("5-"))
    assert "### 5.3" in ch5.text and "### 5.4" in ch5.text


def test_short_docs_split_on_h2():
    docs = {d.doc_id: d for d in load_documents(DOCS).documents}
    ids = [c.section_id for c in chunk_document(docs["hr-salary-bands"])]
    assert ids == ["band-structure", "annual-bonus", "salary-reviews", "confidentiality"]


def test_front_matter_is_validated():
    with pytest.raises(ValueError):
        parse_markdown("# no front matter")
    with pytest.raises(ValueError):
        parse_markdown("---\ntitle: x\ndoc_id: y\nteam: marketing\ndate: 2026-01-01\nversion: 1\n---\nbody")


def test_slugify():
    assert slugify("5.3 Working from Another Location") == "5-3-working-from-another-location"
    assert slugify("Band Structure") == "band-structure"
