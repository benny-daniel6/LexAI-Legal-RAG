"""Chunking, PDF extraction (on a PDF generated in tmp_path) and citation scoring."""
import fitz  # PyMuPDF
import pytest

from backend.utils.citation_builder import build_citations, l2_to_confidence, label_confidence
from backend.utils.pdf_processor import _make_doc_id, _split_into_chunks, extract_chunks


# ── Chunking ──────────────────────────────────────────────────────────────────

def test_short_text_is_a_single_chunk():
    text = "This Agreement is governed by the laws of India."
    assert _split_into_chunks(text, max_chars=1500) == [(0, len(text))]


def test_empty_text_has_no_chunks():
    assert _split_into_chunks("", max_chars=100) == []


def test_long_text_chunks_are_bounded_cover_text_and_overlap():
    text = " ".join(f"Clause {i} sets out an obligation of the receiving party." for i in range(200))
    spans = _split_into_chunks(text, max_chars=500, overlap_chars=50)

    assert len(spans) > 1
    assert spans[0][0] == 0
    assert spans[-1][1] == len(text)
    for start, end in spans:
        assert 0 < end - start <= 500
    for (s1, e1), (s2, _e2) in zip(spans, spans[1:]):
        assert s1 < s2 < e1, "consecutive chunks should overlap and make progress"


def test_chunker_prefers_paragraph_boundaries():
    para = "A" * 300
    text = f"{para}\n\n{para}\n\n{para}"
    spans = _split_into_chunks(text, max_chars=500, overlap_chars=0)
    first_start, first_end = spans[0]
    assert text[first_start:first_end].endswith("\n\n")


# ── PDF extraction ────────────────────────────────────────────────────────────

def _make_pdf(path, pages):
    doc = fitz.open()
    for body in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 800), body, fontsize=10)
    doc.save(str(path))
    doc.close()


def test_extract_chunks_from_generated_pdf(tmp_path):
    pdf = tmp_path / "nda.pdf"
    _make_pdf(
        pdf,
        [
            "1. Confidentiality. The Receiving Party shall hold all Confidential Information in strict confidence.",
            "2. Term. This Agreement remains in force for a period of three (3) years from the Effective Date.",
        ],
    )

    info = extract_chunks(str(pdf))

    assert info.page_count == 2
    assert info.filename == "nda.pdf"
    assert {c.page_num for c in info.chunks} == {1, 2}
    assert all(c.doc_id == info.doc_id for c in info.chunks)
    assert all(c.chunk_id.startswith(f"{info.doc_id}_p") for c in info.chunks)
    assert any("Confidential Information" in c.text for c in info.chunks)
    assert all(len(c.bbox) == 4 for c in info.chunks)


def test_doc_id_is_content_hash(tmp_path):
    a, b, c = tmp_path / "a.pdf", tmp_path / "b.pdf", tmp_path / "c.pdf"
    a.write_bytes(b"%PDF-1.4 same bytes")
    b.write_bytes(b"%PDF-1.4 same bytes")
    c.write_bytes(b"%PDF-1.4 different bytes")

    assert _make_doc_id(str(a)) == _make_doc_id(str(b))
    assert _make_doc_id(str(a)) != _make_doc_id(str(c))
    assert len(_make_doc_id(str(a))) == 12


# ── Citation scoring ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("dist, conf", [(0.0, 1.0), (1.0, 0.5), (2.0, 0.0), (3.0, 0.0), (-0.5, 1.0)])
def test_distance_to_confidence_is_clamped(dist, conf):
    assert l2_to_confidence(dist) == pytest.approx(conf)


def test_confidence_labels():
    assert label_confidence(0.80)[0] == "HIGH"
    assert label_confidence(0.60)[0] == "MEDIUM"
    assert label_confidence(0.30)[0] == "LOW"


def test_build_citations_filters_dedupes_and_sorts():
    docs = ["clause A", "clause B", "clause A", "clause C"]
    metas = [
        {"chunk_id": "a", "source_file": "x.pdf", "page_num": 1},
        {"chunk_id": "b", "source_file": "x.pdf", "page_num": 2},
        {"chunk_id": "a2", "source_file": "x.pdf", "page_num": 1},
        {"chunk_id": "c", "source_file": "x.pdf", "page_num": 3},
    ]
    dists = [0.6, 0.2, 0.6, 1.8]  # conf: 0.70, 0.90, 0.70 (dup), 0.10 (filtered)

    cits = build_citations(docs, metas, dists, confidence_threshold=0.45)

    assert [c.chunk_id for c in cits] == ["b", "a"]
    assert cits[0].confidence_label == "HIGH"
    assert cits[1].confidence_label == "MEDIUM"
