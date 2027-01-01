"""Unit tests for token-based structure-aware hierarchical parent-child chunking."""

from app.services.document_structure import parse_structured_document
from app.services.hierarchical_chunker import (
    chunk_structured_document,
    split_sentences_preserve_science,
)


def _word_token_counter(text: str) -> int:
    """Deterministic fast token counter for verifying exact chunk sizing bounds."""
    return len(text.split())


def _make_sentences(prefix: str, count: int, words_per_sentence: int = 18) -> str:
    sentences = []
    for i in range(count):
        filler = " ".join(f"tok{j}" for j in range(words_per_sentence - 4))
        sentences.append(f"{prefix} sentence {i} {filler}.")
    return " ".join(sentences)


def test_sentence_splitter_protects_scientific_abbreviations():
    text = (
        "Smith et al. achieved 0.94 F1 (Fig. 1) on PubMedQA. "
        "See Eq. (2) and Table 1 (e.g., BERT vs. BGE). "
        "Next sentence starts cleanly here."
    )
    sents = split_sentences_preserve_science(text)
    assert len(sents) == 3
    assert sents[0].startswith("Smith et al.")
    assert "0.94 F1 (Fig. 1)" in sents[0]
    assert sents[1].startswith("See Eq. (2)")
    assert sents[2] == "Next sentence starts cleanly here."


def test_parent_child_token_bounds_and_section_isolation():
    pages = [
        {
            "page_number": 1,
            "text": (
                "Abstract\n"
                + _make_sentences("Abstract", 8, 18)
                + "\n\n1. Introduction\n"
                + _make_sentences("IntroA", 35, 18)
                + "\n\n1.1 Motivation\n"
                + _make_sentences("IntroB", 35, 18)
            ),
        },
        {
            "page_number": 2,
            "text": (
                "2. Methodology\n"
                + _make_sentences("MethodA", 65, 18)
                + "\n\n2.1 Experimental Setup\n"
                + _make_sentences("SetupB", 40, 18)
            ),
        },
        {
            "page_number": 4,
            "text": (
                "References\n"
                "[1] Doe et al. Reference Entry Should Be Excluded. 2024.\n"
                "[2] Lee et al. Another Reference Entry. 2025.\n"
            ),
        },
    ]
    doc = parse_structured_document(pages=pages)
    result = chunk_structured_document(
        doc,
        paper_identifier="paper-1",
        parent_min_tokens=800,
        parent_max_tokens=1200,
        child_min_tokens=250,
        child_max_tokens=450,
        child_overlap_tokens=50,
        chunking_version="v2-hierarchical",
        exclude_references=True,
        token_counter=_word_token_counter,
    )

    parents = result["parents"]
    children = result["children"]

    assert len(parents) >= 3
    assert len(children) > len(parents)

    parent_by_uid = {p["chunk_uid"]: p for p in parents}
    for p in parents:
        assert p["chunk_level"] == "parent"
        assert p["token_count"] <= 1200
        assert p["section_name"] != "References"
        assert p["page_number"] in (1, 2)

    for c in children:
        assert c["chunk_level"] == "child"
        assert c["token_count"] <= 450
        assert c["parent_chunk_uid"] in parent_by_uid
        # Child never crosses parent section boundary
        assert c["section_name"] == parent_by_uid[c["parent_chunk_uid"]]["section_name"]
        assert c["chunking_version"] == "v2-hierarchical"

    # References excluded by default
    assert all("Reference Entry" not in c["content"] for c in children)


def test_tables_equations_duplicate_paragraphs_and_extremely_long_runon():
    long_runon = " ".join(f"word{i}" for i in range(950))  # No sentence punctuation
    pages = [
        {
            "page_number": 3,
            "text": (
                "3. Results\n"
                "Repeated observation paragraph with enough characters to trigger deduplication across artifacts.\n\n"
                "Repeated observation paragraph with enough characters to trigger deduplication across artifacts.\n\n"
                "Table 1: Benchmark F1 scores across models.\n"
                "Model   | Precision | Recall\n"
                "BGE     | 0.89      | 0.85\n\n"
                "$$\\text{Recall}@k = \\frac{|R \\cap T_k|}{|R|}$$\n\n" + long_runon
            ),
        }
    ]
    doc = parse_structured_document(pages=pages)
    res = chunk_structured_document(
        doc,
        paper_identifier="paper-2",
        parent_min_tokens=800,
        parent_max_tokens=1200,
        child_min_tokens=250,
        child_max_tokens=450,
        child_overlap_tokens=50,
        token_counter=_word_token_counter,
    )

    children = res["children"]
    assert children
    # All chunks bounded <= 450 tokens even with unpunctuated 950-word text
    assert all(c["token_count"] <= 450 for c in children)
    assert all(c["page_number"] == 3 for c in children)

    # Duplicate paragraph appears only once
    joined = "\n".join(c["content"] for c in res["parents"])
    assert joined.count("trigger deduplication across artifacts") == 1

    # Table and caption stayed together in the same child chunk
    table_children = [c for c in children if "Table 1:" in c["content"]]
    assert len(table_children) == 1
    assert "BGE     | 0.89" in table_children[0]["content"]


def test_short_sections_and_missing_page_numbers_preserved():
    doc = parse_structured_document(
        sections_dict={
            "Abstract": "Concise abstract without PDF page info.",
            "Limitations": "Short limitation statement.",
        }
    )
    res = chunk_structured_document(
        doc,
        paper_identifier="html-paper",
        token_counter=_word_token_counter,
    )
    assert len(res["parents"]) == 2
    assert len(res["children"]) == 2
    assert all(c["page_number"] is None for c in res["children"])
    assert [c["section_name"] for c in res["children"]] == ["Abstract", "Limitations"]


def test_tail_balanced_children_avoid_tiny_slivers():
    sentence = (
        "Adaptive hierarchical splitting balances multi-paragraph scientific context cleanly "
        "without cutting critical definitions or producing tiny orphaned trailing sentences."
    )  # 18 words per sentence
    # 27 sentences = 486 words: previously split ~440 + ~46 sliver; should now balance evenly
    section_text = " ".join([sentence] * 27)
    doc = parse_structured_document(sections_dict={"Methodology": section_text})
    res = chunk_structured_document(
        doc,
        paper_identifier="balanced-paper",
        parent_min_tokens=800,
        parent_max_tokens=1200,
        child_min_tokens=250,
        child_max_tokens=450,
        child_overlap_tokens=50,
        token_counter=_word_token_counter,
    )
    children = res["children"]
    assert len(children) == 2
    assert all(200 <= c["token_count"] <= 350 for c in children)


def test_no_overlap_across_subsection_boundaries():
    raw_text = "2. Methodology\n" + (
        "Standard encoder preprocessing step runs before batching. " * 25
    ) + "Unique methodology tail marker sentence.\n\n" "2.1 Experimental Setup\n" + (
        "Experiments used 384D BGE vectors with deterministic cosine evaluation. " * 20
    )
    doc = parse_structured_document(raw_text=raw_text)
    res = chunk_structured_document(
        doc,
        paper_identifier="subsec-isolation",
        parent_min_tokens=800,
        parent_max_tokens=1200,
        child_min_tokens=250,
        child_max_tokens=450,
        child_overlap_tokens=50,
        token_counter=_word_token_counter,
    )
    setup_children = [
        c for c in res["children"] if c["subsection_name"] == "2.1 Experimental Setup"
    ]
    assert len(setup_children) >= 1
    assert all(
        "Unique methodology tail marker sentence." not in c["content"] for c in setup_children
    )


def test_child_chunks_clamped_under_bge_512_limit_and_parent_tail_balanced():
    # ~1,656 words (92 * 18) across multiple paragraphs inside one section:
    # parents should balance inside [750, 1150] instead of leaving a tiny remainder,
    # and passing child_max_tokens=600 must still clamp <= 510 (BGE 512 limit with special tokens).
    paragraphs = "\n\n".join(_make_sentences(f"P{i}", 10, 18) for i in range(9))
    doc = parse_structured_document(sections_dict={"Methodology": paragraphs})
    res = chunk_structured_document(
        doc,
        paper_identifier="bge-limit-paper",
        parent_min_tokens=800,
        parent_max_tokens=1200,
        child_min_tokens=250,
        child_max_tokens=600,
        child_overlap_tokens=50,
        token_counter=_word_token_counter,
    )
    parents = res["parents"]
    children = res["children"]

    assert len(parents) == 2
    assert all(650 <= p["token_count"] <= 1200 for p in parents)
    assert all(c["token_count"] <= 510 for c in children)
    assert [c["chunk_index"] for c in children] == list(range(len(children)))
    parent_uids = {p["chunk_uid"] for p in parents}
    assert all(c["parent_chunk_uid"] in parent_uids for c in children)


def test_modular_rag_package_exports_match_facades():
    from app.rag.chunking import chunk_structured_document as rag_chunk
    from app.rag.chunking import parse_structured_document as rag_parse
    from app.rag.embedding import BGE_EMBEDDING_MODEL, get_embedding_provider
    from app.rag.extraction import download_and_extract_pdf, extract_pdf_pages
    from app.rag.retrieval import similarity_search, store_paper_chunks

    assert rag_chunk is chunk_structured_document
    assert rag_parse is parse_structured_document
    assert BGE_EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    assert callable(get_embedding_provider)
    assert callable(download_and_extract_pdf)
    assert callable(extract_pdf_pages)
    assert callable(similarity_search)
    assert callable(store_paper_chunks)
