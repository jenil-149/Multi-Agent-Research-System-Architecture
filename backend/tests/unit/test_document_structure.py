"""Unit tests for structure-aware academic document parsing and page preservation."""

import io

import pytest
from app.agents.nodes.pdf_extractor_node import pdf_extractor_node
from app.services.document_structure import detect_heading_hierarchy, parse_structured_document
from app.services.pdf_service import _extract_pdf_pages, download_and_extract_pdf


def _build_multipage_academic_pdf() -> bytes:
    """Create a synthetic multi-page academic PDF with headings, subsections, table, and equations."""
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)

    # Page 1
    page1_lines = [
        "Journal of Autonomous Review Systems",
        "Abstract",
        "We study hierarchical document chunking for scientific retrieval.",
        "1. Introduction",
        "Chunking across arbitrary character boundaries fragments context.",
        "1.1 Background",
        "Academic papers organize evidence into hierarchical sections.",
        "Page 1",
    ]
    y = 780
    for line in page1_lines:
        pdf.drawString(50, y, line)
        y -= 24
    pdf.showPage()

    # Page 2
    page2_lines = [
        "Journal of Autonomous Review Systems",
        "2. Methodology",
        "We preserve tables, equations, and subsection structure.",
        "2.1 Experimental Setup",
        "Models were evaluated across benchmark datasets.",
        "Table 1: Retrieval precision across chunkers.",
        "Method   | Recall@5 | MRR",
        "Fixed    | 0.61     | 0.52",
        "Hierarchy| 0.84     | 0.76",
        "$$L(\\theta) = -\\sum \\log P(y_i | x_i)$$",
        "Page 2",
    ]
    y = 780
    for line in page2_lines:
        pdf.drawString(50, y, line)
        y -= 24
    pdf.showPage()

    # Page 3
    page3_lines = [
        "Journal of Autonomous Review Systems",
        "3. Results",
        "Hierarchical chunking improved recall by 23 points.",
        "Limitations",
        "Scanned PDFs without embedded text require OCR.",
        "Conclusion",
        "Structure-aware parsing preserves scientific traceability.",
        "References",
        "[1] Smith et al. Structured Scientific RAG. 2025.",
        "Page 3",
    ]
    y = 780
    for line in page3_lines:
        pdf.drawString(50, y, line)
        y -= 24
    pdf.save()
    return buf.getvalue()


def test_multipage_pdf_preserves_pages_headings_tables_and_equations():
    pdf_bytes = _build_multipage_academic_pdf()
    pages = _extract_pdf_pages(pdf_bytes)
    assert [p["page_number"] for p in pages] == [1, 2, 3]

    doc = parse_structured_document(pages=pages)
    assert doc["has_page_numbers"] is True
    sections = doc["sections"]

    names = [s["section_name"] for s in sections]
    assert names == [
        "Abstract",
        "1. Introduction",
        "2. Methodology",
        "3. Results",
        "Limitations",
        "Conclusion",
        "References",
    ]

    # Running header and footer noise stripped
    all_text = " ".join(
        b["text"] for s in sections for sub in s["subsections"] for b in sub["blocks"]
    )
    assert "Journal of Autonomous Review Systems" not in all_text
    assert "Page 1" not in all_text

    # Subsection hierarchy and page numbers preserved
    intro = sections[1]
    assert intro["page_start"] == 1
    assert [sub["name"] for sub in intro["subsections"]] == [None, "1.1 Background"]

    methods = sections[2]
    assert methods["page_start"] == 2
    setup_sub = methods["subsections"][1]
    assert setup_sub["name"] == "2.1 Experimental Setup"
    block_types = [b["block_type"] for b in setup_sub["blocks"]]
    assert "table" in block_types
    assert "equation" in block_types

    table_block = next(b for b in setup_sub["blocks"] if b["block_type"] == "table")
    assert "Table 1:" in table_block["text"]
    assert "Hierarchy| 0.84" in table_block["text"]
    assert table_block["page_number"] == 2

    refs = sections[-1]
    assert refs["is_reference"] is True
    assert refs["page_start"] == 3


def test_heading_detection_avoids_prose_and_preserves_acronyms():
    assert detect_heading_hierarchy("RNA-Seq Differential Analysis") is not None
    assert (
        detect_heading_hierarchy("RNA-Seq Differential Analysis")["display_name"]
        == "RNA-Seq Differential Analysis"
    )
    assert detect_heading_hierarchy("II. RELATED WORK")["level"] == 1
    assert detect_heading_hierarchy("A. Ablation Study")["level"] == 2

    # Prose sentences, compound words, captions, and formulas must NOT become headings
    assert detect_heading_hierarchy("Methodology shows strong improvements over baselines.") is None
    assert detect_heading_hierarchy("Architecture-specific tuning improved F1 by 4%.") is None
    assert detect_heading_hierarchy("Table 2: Hyperparameter sensitivity analysis.") is None
    assert detect_heading_hierarchy("A transformer model requires large memory.") is None
    assert detect_heading_hierarchy("2024 accuracy reached 95.2% on benchmark.") is None


def test_missing_empty_and_repeated_headings_and_hyphenation():
    raw_text = """
    Unheaded introductory paragraph with hyphen-
    ated line wrap across lines.

    1. Related Work

    2. Related Work
    First study on domain retrieval.

    2. Related Work
    Second distinct subsection or repeated section content.
    """
    doc = parse_structured_document(raw_text=raw_text)
    assert doc["has_page_numbers"] is False
    sections = doc["sections"]

    # Empty "1. Related Work" is dropped without corrupting subsequent sections
    names = [s["section_name"] for s in sections]
    assert names == ["Document Body", "2. Related Work", "2. Related Work"]
    assert "hyphenated line wrap" in sections[0]["subsections"][0]["blocks"][0]["text"]
    assert sections[0]["subsections"][0]["blocks"][0]["page_number"] is None


@pytest.mark.asyncio
async def test_download_and_extract_pdf_include_structure_preserves_legacy_default(monkeypatch):
    pdf_bytes = _build_multipage_academic_pdf()

    async def mock_download(url: str) -> bytes:
        return pdf_bytes

    monkeypatch.setattr("app.services.pdf_service._download_pdf", mock_download)

    legacy = await download_and_extract_pdf("https://example.org/paper.pdf")
    assert set(legacy.keys()) == {"raw_text", "sections"}

    structured = await download_and_extract_pdf(
        "https://example.org/paper.pdf", include_structure=True
    )
    assert structured["structured"]["has_page_numbers"] is True
    assert len(structured["pages"]) == 3
    assert any(s["is_reference"] for s in structured["structured"]["sections"])


@pytest.mark.asyncio
async def test_pdf_extractor_node_populates_structured_pdf_contents_compatibly(monkeypatch):
    pdf_bytes = _build_multipage_academic_pdf()

    async def mock_download(url: str) -> bytes:
        return pdf_bytes

    monkeypatch.setattr("app.services.pdf_service._download_pdf", mock_download)

    state = {
        "approved_papers": [
            {
                "arxiv_id": "2401.12345",
                "title": "Hierarchical Chunking Study",
                "abstract": "Fallback abstract.",
            }
        ]
    }
    result = await pdf_extractor_node(state)
    assert result["current_step"] == "pdf_extraction_completed"
    # Backward-compatible flat canonical sections remain intact
    assert "methods" in result["extracted_pdf_contents"]["2401.12345"]
    # Full structured tree with page numbers, subsections, and references is preserved
    structured = result["structured_pdf_contents"]["2401.12345"]
    assert structured["has_page_numbers"] is True
    assert any(s["section_name"] == "2. Methodology" for s in structured["sections"])


def test_roman_numeral_top_level_sections_not_demoted_to_subsections():
    raw_text = (
        "Abstract\nWe evaluate sparse attention kernels.\n\n"
        "I. INTRODUCTION\nLong context windows strain KV memory.\n\n"
        "II. RELATED WORK\nPrior sliding-window work dropped early sinks.\n\n"
        "IV. EVALUATION\nEvaluated on LongBench.\n\n"
        "V. CONCLUSION\nSparse sinks preserve accuracy.\n\n"
        "X. APPENDIX\nExtra proof details."
    )
    doc = parse_structured_document(raw_text=raw_text)
    sections = doc["sections"]
    assert [s["section_name"] for s in sections] == [
        "Abstract",
        "I. INTRODUCTION",
        "II. RELATED WORK",
        "IV. EVALUATION",
        "V. CONCLUSION",
        "X. APPENDIX",
    ]
    assert all(len(s["subsections"]) == 1 and s["subsections"][0]["name"] is None for s in sections)


def test_unnumbered_subheadings_promoted_within_active_section():
    raw_text = (
        "Abstract\nStudy summary.\n\n"
        "Materials and Methods\nOverview of wet-lab setup.\n\n"
        "Cell Culture\nHeLa cells were grown in DMEM at 37C.\n\n"
        "Statistical Analysis\nTwo-sided Mann-Whitney U tests were applied.\n\n"
        "Results\nAll primary endpoints were met."
    )
    doc = parse_structured_document(raw_text=raw_text)
    sections = doc["sections"]
    assert [s["section_name"] for s in sections] == [
        "Abstract",
        "Materials and Methods",
        "Results",
    ]
    methods_subs = [sub["name"] for sub in sections[1]["subsections"]]
    assert methods_subs == [None, "Cell Culture", "Statistical Analysis"]


def test_prose_equals_not_split_as_equation():
    raw_text = (
        "2. Methodology\n"
        "Setting batch_size = 32 and p = 0.01 during training improved convergence "
        "without increasing gradient variance.\n\n"
        "$$L = \\sum_i -\\log P(y_i | x_i)$$"
    )
    doc = parse_structured_document(raw_text=raw_text)
    blocks = doc["sections"][0]["subsections"][0]["blocks"]
    block_types = [b["block_type"] for b in blocks]
    assert block_types == ["paragraph", "equation"]
    assert "batch_size = 32" in blocks[0]["text"]


def test_two_column_pdf_extraction_deinterleaves_columns():
    from io import BytesIO

    from app.services.pdf_service import _extract_pdf_pages
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(200, 760, "Two-Column Scientific Paper")
    for idx in range(12):
        y = 720 - idx * 18
        c.drawString(48, y, f"LEFT_COL_LINE_{idx:02d} left column narrative content.")
        c.drawString(320, y, f"RIGHT_COL_LINE_{idx:02d} right column continuation text.")
    c.showPage()
    c.save()

    pages = _extract_pdf_pages(buf.getvalue())
    assert len(pages) == 1
    text = pages[0]["text"]
    assert "LEFT_COL_LINE_11" in text
    assert "RIGHT_COL_LINE_00" in text
    assert text.index("LEFT_COL_LINE_11") < text.index("RIGHT_COL_LINE_00")


def test_wrapped_multiline_heading_and_single_word_title_guard():
    raw_text = (
        "II. SYSTEM ARCHITECTURE\n"
        "High-level overview paragraph.\n\n"
        "B. Warp-Specialized Producer Consumer\n"
        "Pipeline\n"
        "Four producer warps issue bulk tensor copies asynchronously.\n\n"
        "Throughput\n"
        "Remained stable without falsely creating a standalone section."
    )
    doc = parse_structured_document(raw_text=raw_text)
    sections = doc["sections"]
    assert len(sections) == 1
    assert sections[0]["section_name"] == "II. SYSTEM ARCHITECTURE"
    subs = [s["name"] for s in sections[0]["subsections"]]
    assert subs == [None, "B. Warp-Specialized Producer Consumer Pipeline"]
    sub_text = " ".join(b["text"] for b in sections[0]["subsections"][1]["blocks"])
    assert "Throughput" in sub_text


def test_unequal_two_column_pdf_keeps_left_tail_in_left_column():
    from io import BytesIO

    from app.services.pdf_service import _extract_pdf_pages
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    # Left column has 10 lines; right column stops at line 7 so left lines 8..9 extend lower.
    for idx in range(10):
        y = 720 - idx * 16
        c.drawString(44, y, f"LEFT_UNBALANCED_{idx:02d} left prose line.")
        if idx < 7:
            c.drawString(316, y, f"RIGHT_SHORTER_{idx:02d} right prose line.")
    c.showPage()
    c.save()

    pages = _extract_pdf_pages(buf.getvalue())
    text = pages[0]["text"]
    assert text.index("LEFT_UNBALANCED_09") < text.index("RIGHT_SHORTER_00")


def test_roman_title_case_after_lettered_subsections_and_contiguous_sequence():
    # Stateless detect_heading_hierarchy handles Title-Case Roman headings as level 1
    assert detect_heading_hierarchy("I. System Overview")["level"] == 1
    assert detect_heading_hierarchy("V. Empirical Ablations")["level"] == 1
    assert detect_heading_hierarchy("X. Hyperparameter Settings")["level"] == 1
    assert detect_heading_hierarchy("B) Sensitivity Analysis")["level"] == 2
    assert detect_heading_hierarchy("IV-A. Encoder Blocks")["level"] == 2
    assert detect_heading_hierarchy("I Observed Stronger Results") is None

    # After A./B. subsections inside IV., section V. Empirical Ablations remains top-level (level 1),
    # whereas an I. heading directly following H. stays level 2 inside its enclosing section.
    raw_text = (
        "IV. Experimental Evaluation\n"
        "Main benchmark overview.\n\n"
        "A. Dataset Splits\n"
        "Train/val/test splits.\n\n"
        "B. Baseline Comparison\n"
        "Baseline table summary.\n\n"
        "V. Empirical Ablations\n"
        "Top-level ablation section even after B. subsection.\n\n"
        "X. Hyperparameter Appendix\n"
        "Learning rate schedules.\n\n"
        "VI. Extended Subsections\n"
        "H. Memory Footprint\n"
        "Peak VRAM trace.\n\n"
        "I. Latency Breakdown\n"
        "Per-layer kernel timings."
    )
    doc = parse_structured_document(raw_text=raw_text)
    sections = doc["sections"]
    assert [s["section_name"] for s in sections] == [
        "IV. Experimental Evaluation",
        "V. Empirical Ablations",
        "X. Hyperparameter Appendix",
        "VI. Extended Subsections",
    ]
    assert [sub["name"] for sub in sections[0]["subsections"]] == [
        None,
        "A. Dataset Splits",
        "B. Baseline Comparison",
    ]
    assert [sub["name"] for sub in sections[3]["subsections"]] == [
        "H. Memory Footprint",
        "I. Latency Breakdown",
    ]


def test_biomedical_unnumbered_subsections_preserve_canonical_and_endmatter_sections():
    raw_text = (
        "Abstract\n"
        "Prospective clinical biomarker validation.\n\n"
        "Materials and Methods\n"
        "Patients were enrolled under institutional protocol.\n\n"
        "qPCR Validation\n"
        "TaqMan probes quantified target transcripts in triplicate.\n\n"
        "2D Gel Electrophoresis\n"
        "Proteins were separated across pH 4-7 gradients.\n\n"
        "Immunofluorescence and Confocal Microscopy\n"
        "Stained sections were imaged at 40x magnification.\n\n"
        "Results\n"
        "Biomarker expression correlated with response.\n\n"
        "Conclusion\n"
        "Assay reproducibly stratified responders.\n\n"
        "Acknowledgments\n"
        "Supported by clinical research grant R01.\n\n"
        "Appendix\n"
        "Supplemental antibody catalog."
    )
    doc = parse_structured_document(raw_text=raw_text)
    sections = doc["sections"]
    assert [s["section_name"] for s in sections] == [
        "Abstract",
        "Materials and Methods",
        "Results",
        "Conclusion",
        "Acknowledgments",
        "Appendix",
    ]
    assert sections[1]["canonical_name"] == "methods"
    assert [sub["name"] for sub in sections[1]["subsections"]] == [
        None,
        "qPCR Validation",
        "2D Gel Electrophoresis",
        "Immunofluorescence and Confocal Microscopy",
    ]


def test_short_prose_equals_not_split_as_equation_while_formulas_kept():
    raw_text = (
        "2. Methodology\n"
        "Here lr = 0.001 during warmup. Using alpha = 0.1 consistently. "
        "Setting batch_size = 32 works well across runs.\n\n"
        "f(x) = Wx + b\n\n"
        "(1) E = mc^2\n\n"
        "$$L(\\theta) = -\\sum \\log P(y_i | x_i)$$"
    )
    doc = parse_structured_document(raw_text=raw_text)
    blocks = doc["sections"][0]["subsections"][0]["blocks"]
    block_types = [b["block_type"] for b in blocks]
    assert block_types == ["paragraph", "equation", "equation", "equation"]
    assert "lr = 0.001" in blocks[0]["text"]
    assert "batch_size = 32" in blocks[0]["text"]


def test_multiline_figure_and_table_captions_grouped():
    raw_text = (
        "3. Results\n"
        "Figure 2: Attention entropy distribution across thirty-two\n"
        "transformer layers evaluated on long-context retrieval benchmarks\n"
        "showing progressive head specialization under\n"
        "sparse sink retention.\n"
        "(a) Baseline uniform eviction. (b) Hierarchical sink retention.\n\n"
        "Follow-up body discussion after figure caption.\n\n"
        "Model | Recall@5 | MRR\n"
        "Fixed | 0.72 | 0.61\n"
        "Hier  | 0.96 | 0.92\n"
        "Table 2: Benchmark retrieval metrics measured across\n"
        "three scientific domains using BGE embeddings."
    )
    doc = parse_structured_document(raw_text=raw_text)
    blocks = doc["sections"][0]["subsections"][0]["blocks"]
    assert [b["block_type"] for b in blocks] == ["figure_caption", "paragraph", "table"]
    assert "sparse sink retention." in blocks[0]["text"]
    assert "(a) Baseline uniform eviction." in blocks[0]["text"]
    assert "Table 2:" in blocks[2]["text"]
    assert "three scientific domains using BGE embeddings." in blocks[2]["text"]


def test_decimal_multiplier_and_capitalized_line_wrap_not_misclassified_as_headings():
    raw_text = (
        "I. INTRODUCTION\n"
        "Unconstrained 3D Gaussian Splatting\n"
        "allocates over 4.8 million primitives per scene.\n\n"
        "IV. CONCLUSION\n"
        "Structured visibility pruning achieves a\n"
        "3.93x primitive compression factor with\n"
        "only 0.05 dB PSNR loss."
    )
    doc = parse_structured_document(raw_text=raw_text)
    sections = doc["sections"]
    assert [s["section_name"] for s in sections] == ["I. INTRODUCTION", "IV. CONCLUSION"]
    assert [sub["name"] for sub in sections[0]["subsections"]] == [None]
    assert "Unconstrained 3D Gaussian Splatting allocates" in (
        sections[0]["subsections"][0]["blocks"][0]["text"]
    )
    assert "3.93x primitive compression factor with only 0.05 dB PSNR loss." in (
        sections[1]["subsections"][0]["blocks"][0]["text"]
    )


def test_single_space_pdf_table_with_underscores_grouped_as_table_not_subsection():
    raw_text = (
        "II. CRYOGENIC HARDWARE\n"
        "Decoder Distance Latency_ns Logical_Err\n"
        "MWPM-RoomTemp d=11 1180 1.9e-5\n"
        "CryoUF-Systolic d=11 390 2.1e-5\n\n"
        "B. Thermal Budget Calibration\n"
        "Clock gating cuts static leakage by 64 percent."
    )
    doc = parse_structured_document(raw_text=raw_text)
    sections = doc["sections"]
    assert [s["section_name"] for s in sections] == ["II. CRYOGENIC HARDWARE"]
    subs = sections[0]["subsections"]
    assert [sub["name"] for sub in subs] == [None, "B. Thermal Budget Calibration"]
    assert subs[0]["blocks"][0]["block_type"] == "table"
    assert "CryoUF-Systolic d=11 390 2.1e-5" in subs[0]["blocks"][0]["text"]
