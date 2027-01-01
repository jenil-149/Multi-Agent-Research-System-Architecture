"""Structural block segmentation (paragraphs, tables, captions, equations) and document parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from app.rag.chunking.heading_detector import (
    _ALL_CANONICAL_LOOKUP,
    _DISPLAY_MATH_DELIM_RE,
    _ENDMATTER_HEADINGS,
    _LETTER_SUBSECTION_PREDECESSORS,
    _REFERENCE_CANONICALS,
    _SENTENCE_VERB_HINTS,
    _TABLE_OR_FIGURE_CAPTION_RE,
    detect_heading_hierarchy,
    format_canonical_fallback,
    normalize_heading_key,
    preserve_heading_display,
    strip_repeated_page_noise,
)

_EQUATION_CMD_OR_OP_RE = re.compile(
    r"(?:\\frac|\\sum|\\int|\\prod|\\sqrt|\\mathcal|\\mathbf|\\alpha|\\beta|\\gamma|\\theta|\\lambda"
    r"|[≈≤≥∑∏∫∂∇∈∀∃→←↔])"
)
_EQUATION_NUMBERED_RE = re.compile(
    r"^(?:[^\n]{3,140}[=<>~+\-*/].*\(\d+(?:\.\d+)?\)\s*$|\(\d+(?:\.\d+)?\)\s+[^\n]{1,120}[=<>~+\-*/])"
)
_DISPLAY_MATH_END_RE = re.compile(r"(?:\$\$|\\\]|\\end\{(?:equation|align|gather)\*?\})\s*$")
_SYMBOLIC_LHS_RE = re.compile(r"^[A-Za-z_\\][A-Za-z0-9_{}^\\()*, ]{0,24}$")
_PROSE_EQ_STOPWORDS = frozenset(
    {
        "setting",
        "using",
        "where",
        "when",
        "here",
        "there",
        "with",
        "for",
        "after",
        "before",
        "while",
        "patients",
        "samples",
        "models",
        "training",
        "consistently",
        "improved",
        "gives",
        "yields",
        "denotes",
        "equals",
        "represents",
        "requires",
        "uses",
        "used",
        "trained",
        "evaluated",
        "reported",
        "works",
    }
)
_CAPTION_CONTINUATION_HINT_RE = re.compile(
    r"^(?:\([a-z0-9]+\)|error\s+bars|shaded|bold\s+values|dashed|notes?:|source:)",
    re.IGNORECASE,
)


@dataclass
class DocumentBlock:
    """Single structural content block within a section/subsection."""

    block_type: str  # "paragraph" | "table" | "equation" | "figure_caption" | "bibliography"
    text: str
    page_number: Optional[int] = None


@dataclass
class DocumentSubsection:
    """Subsection container inside a top-level paper section."""

    name: Optional[str]
    blocks: list[DocumentBlock] = field(default_factory=list)
    page_start: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "page_start": self.page_start,
            "blocks": [
                {
                    "block_type": b.block_type,
                    "text": b.text,
                    "page_number": b.page_number,
                }
                for b in self.blocks
            ],
        }


@dataclass
class DocumentSection:
    """Top-level section preserving original title, canonical key, and subsection tree."""

    section_name: str
    canonical_name: Optional[str] = None
    is_reference: bool = False
    page_start: Optional[int] = None
    subsections: list[DocumentSubsection] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_name": self.section_name,
            "canonical_name": self.canonical_name,
            "is_reference": self.is_reference,
            "page_start": self.page_start,
            "subsections": [s.to_dict() for s in self.subsections],
        }


def is_standalone_equation_line(line: str) -> bool:
    """Return True only for genuine standalone math/equation lines, never prose containing '='."""
    stripped = line.strip()
    if not stripped or len(stripped) > 160:
        return False
    if _DISPLAY_MATH_DELIM_RE.match(stripped):
        return True
    if _EQUATION_CMD_OR_OP_RE.search(stripped):
        return True
    if _EQUATION_NUMBERED_RE.match(stripped):
        return True
    if "=" in stripped:
        lhs, rhs = stripped.split("=", 1)
        lhs_clean = lhs.strip()
        rhs_clean = rhs.strip()
        if not lhs_clean or not rhs_clean:
            return False
        words = stripped.split()
        lower_words = [w.lower().strip(".,;:") for w in words]
        if any(w in _SENTENCE_VERB_HINTS or w in _PROSE_EQ_STOPWORDS for w in lower_words):
            return False
        if len(words) > 7:
            return False
        if not _SYMBOLIC_LHS_RE.match(lhs_clean):
            return False
        # Multi-word lowercase prose on LHS (e.g. "learning rate =") is not a symbolic equation
        lhs_words = [w for w in lhs_clean.split() if w.isalpha()]
        if len(lhs_words) >= 2 and all(w.islower() and len(w) > 2 for w in lhs_words):
            return False
        # Trailing period on ordinary alphanumeric prose without math operators (except decimals)
        if stripped.endswith(".") and not re.search(r"[+\-*/^_{}()\\]", rhs_clean):
            return False
        return True
    return False


def is_table_row_line(line: str) -> bool:
    """Detect markdown or multi-column aligned table lines."""
    stripped = line.strip()
    if not stripped:
        return False
    if "|" in stripped and stripped.count("|") >= 2:
        return True
    if len(re.findall(r"\S\s{2,}\S", stripped)) >= 2:
        return True
    return False


_NUMERIC_CELL_RE = re.compile(
    r"^(?:[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[x%]?|[A-Za-z_]{1,6}=[\w.\-+]+|[<>]=?0?\.\d+|N/A|-)$"
)
_TABLE_PROSE_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "or",
        "is",
        "was",
        "were",
        "are",
        "for",
        "with",
        "from",
        "that",
        "which",
        "using",
        "across",
        "during",
        "between",
        "under",
        "while",
        "into",
        "over",
    }
)


def _is_single_space_table_data_row(line: str) -> bool:
    """Detect pypdf single-spaced table rows containing multiple numeric/scientific cells."""
    stripped = line.strip()
    if not stripped or stripped.endswith((".", "!", "?", ":")):
        return False
    toks = stripped.split()
    if not (3 <= len(toks) <= 12):
        return False
    if any(t.lower().strip(",;()") in _TABLE_PROSE_STOPWORDS for t in toks):
        return False
    numeric_tail = sum(1 for t in toks[1:] if _NUMERIC_CELL_RE.match(t))
    return numeric_tail >= 2 and numeric_tail * 2 >= len(toks) - 1


def _looks_like_single_space_table_header(line: str) -> bool:
    """Detect single-spaced column header rows immediately preceding numeric PDF table rows."""
    stripped = line.strip()
    if not stripped or stripped.endswith((".", "!", "?", ":")):
        return False
    toks = stripped.split()
    if not (3 <= len(toks) <= 12):
        return False
    if any(t.lower().strip(",;()") in _TABLE_PROSE_STOPWORDS for t in toks):
        return False
    return not any(_NUMERIC_CELL_RE.match(t) for t in toks)


def flush_paragraph_lines(lines: list[str]) -> str:
    """Join wrapped PDF lines into a clean paragraph while fixing soft hyphenations."""
    if not lines:
        return ""
    merged = ""
    for line in lines:
        part = line.strip()
        if not part:
            continue
        if not merged:
            merged = part
        elif (
            merged.endswith("-") and len(merged) >= 2 and merged[-2].islower() and part[0].islower()
        ):
            merged = merged[:-1] + part
        else:
            merged = f"{merged} {part}"
    return merged.strip()


def segment_lines_into_blocks(
    entries: Sequence[tuple[str, Optional[int]]],
    is_reference_section: bool = False,
) -> list[DocumentBlock]:
    """Group (line_text, page_number) entries into coherent structural blocks."""
    blocks: list[DocumentBlock] = []
    para_lines: list[str] = []
    para_page: Optional[int] = None

    def flush_paragraph() -> None:
        nonlocal para_lines, para_page
        text = flush_paragraph_lines(para_lines)
        if text:
            blocks.append(
                DocumentBlock(
                    block_type="bibliography" if is_reference_section else "paragraph",
                    text=text,
                    page_number=para_page,
                )
            )
        para_lines = []
        para_page = None

    idx = 0
    total = len(entries)
    while idx < total:
        raw_line, page_no = entries[idx]
        line = raw_line.strip()

        if not line:
            flush_paragraph()
            idx += 1
            continue

        if is_reference_section:
            if re.match(r"^(?:\[\d+\]|\d+\.\s+[A-Z])", line) and para_lines:
                flush_paragraph()
            if para_page is None:
                para_page = page_no
            para_lines.append(line)
            idx += 1
            continue

        # Display math delimiters ($$...$$, \[...\], \begin{equation}...\end{equation})
        if _DISPLAY_MATH_DELIM_RE.match(line):
            flush_paragraph()
            math_lines = [line]
            math_page = page_no
            if not (_DISPLAY_MATH_END_RE.search(line) and len(line) > 4):
                idx += 1
                while idx < total:
                    next_line, _ = entries[idx]
                    stripped_next = next_line.strip()
                    if not stripped_next:
                        break
                    math_lines.append(stripped_next)
                    if _DISPLAY_MATH_END_RE.search(stripped_next):
                        idx += 1
                        break
                    idx += 1
            else:
                idx += 1
            blocks.append(
                DocumentBlock(
                    block_type="equation",
                    text="\n".join(math_lines),
                    page_number=math_page,
                )
            )
            continue

        # Table or Figure caption + contiguous table rows / wrapped multi-line captions
        if _TABLE_OR_FIGURE_CAPTION_RE.match(line):
            flush_paragraph()
            is_table = line.lower().startswith(("table", "tab."))
            block_lines = [line]
            block_page = page_no
            idx += 1
            while idx < total:
                next_line, _ = entries[idx]
                stripped_next = next_line.strip()
                if not stripped_next:
                    if (
                        is_table
                        and idx + 1 < total
                        and (
                            is_table_row_line(entries[idx + 1][0])
                            or _is_single_space_table_data_row(entries[idx + 1][0])
                            or (
                                _looks_like_single_space_table_header(entries[idx + 1][0])
                                and idx + 2 < total
                                and _is_single_space_table_data_row(entries[idx + 2][0])
                            )
                        )
                    ):
                        idx += 1
                        continue
                    break
                if detect_heading_hierarchy(stripped_next):
                    break
                if _DISPLAY_MATH_DELIM_RE.match(stripped_next) or (
                    is_standalone_equation_line(stripped_next)
                    and not is_table_row_line(stripped_next)
                ):
                    break
                if is_table_row_line(stripped_next) or (
                    is_table
                    and (
                        _is_single_space_table_data_row(stripped_next)
                        or (
                            _looks_like_single_space_table_header(stripped_next)
                            and idx + 1 < total
                            and _is_single_space_table_data_row(entries[idx + 1][0])
                        )
                    )
                ):
                    block_lines.append(stripped_next)
                    idx += 1
                    continue
                if len(block_lines) < 8:
                    prev_incomplete = not block_lines[-1].endswith((".", "!", "?"))
                    if prev_incomplete:
                        block_lines.append(stripped_next)
                        idx += 1
                        continue
                    if _CAPTION_CONTINUATION_HINT_RE.match(stripped_next) or len(block_lines) <= 2:
                        block_lines.append(stripped_next)
                        idx += 1
                        continue
                break
            blocks.append(
                DocumentBlock(
                    block_type="table" if is_table else "figure_caption",
                    text="\n".join(block_lines),
                    page_number=block_page,
                )
            )
            continue

        # Uncaptioned table block followed optionally by Table N caption
        is_single_space_table_start = (
            _looks_like_single_space_table_header(line)
            and idx + 1 < total
            and _is_single_space_table_data_row(entries[idx + 1][0])
            and idx + 2 < total
            and _is_single_space_table_data_row(entries[idx + 2][0])
        ) or (
            _is_single_space_table_data_row(line)
            and idx + 1 < total
            and _is_single_space_table_data_row(entries[idx + 1][0])
        )
        if is_table_row_line(line) or is_single_space_table_start:
            flush_paragraph()
            table_lines = [line]
            table_page = page_no
            idx += 1
            while idx < total:
                next_line, _ = entries[idx]
                stripped_next = next_line.strip()
                if not stripped_next:
                    if idx + 1 < total and _TABLE_OR_FIGURE_CAPTION_RE.match(
                        entries[idx + 1][0].strip()
                    ):
                        idx += 1
                        continue
                    break
                if is_table_row_line(stripped_next) or _is_single_space_table_data_row(
                    stripped_next
                ):
                    table_lines.append(stripped_next)
                    idx += 1
                    continue
                if _TABLE_OR_FIGURE_CAPTION_RE.match(stripped_next):
                    table_lines.append(stripped_next)
                    idx += 1
                    while idx < total and len(table_lines) < 16:
                        cap_line = entries[idx][0].strip()
                        if (
                            not cap_line
                            or detect_heading_hierarchy(cap_line)
                            or table_lines[-1].endswith((".", "!", "?"))
                        ):
                            break
                        table_lines.append(cap_line)
                        idx += 1
                break
            blocks.append(
                DocumentBlock(
                    block_type="table",
                    text="\n".join(table_lines),
                    page_number=table_page,
                )
            )
            continue

        if is_standalone_equation_line(line):
            flush_paragraph()
            blocks.append(DocumentBlock(block_type="equation", text=line, page_number=page_no))
            idx += 1
            continue

        if para_page is None:
            para_page = page_no
        para_lines.append(line)
        idx += 1

    flush_paragraph()
    return blocks


def parse_structured_document(
    pages: Optional[Sequence[dict[str, Any]]] = None,
    raw_text: str = "",
    sections_dict: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Parse extracted PDF pages, raw text, or pre-split sections into a hierarchical structure."""
    normalized_pages: list[dict[str, Any]] = []
    has_page_numbers = False

    if pages:
        for p in pages:
            txt = str(p.get("text") or "").replace("\x00", "")
            pno = p.get("page_number")
            if pno is not None:
                has_page_numbers = True
            if txt.strip():
                normalized_pages.append({"page_number": pno, "text": txt})
    elif raw_text and raw_text.strip():
        normalized_pages = [{"page_number": None, "text": raw_text.replace("\x00", "")}]

    if not normalized_pages and sections_dict:
        fallback_sections: list[DocumentSection] = []
        for sec_key, sec_text in sections_dict.items():
            clean_txt = str(sec_text or "").replace("\x00", "").strip()
            if not clean_txt:
                continue
            clean_key = str(sec_key or "").replace("\x00", "").strip()
            canonical = _ALL_CANONICAL_LOOKUP.get(normalize_heading_key(clean_key))
            display = format_canonical_fallback(clean_key)
            is_ref = (canonical in _REFERENCE_CANONICALS) if canonical else False
            entries = [(ln, None) for ln in clean_txt.splitlines()]
            blocks = segment_lines_into_blocks(entries, is_reference_section=is_ref)
            if blocks:
                fallback_sections.append(
                    DocumentSection(
                        section_name=display,
                        canonical_name=canonical,
                        is_reference=is_ref,
                        page_start=None,
                        subsections=[DocumentSubsection(name=None, blocks=blocks, page_start=None)],
                    )
                )
        return {
            "sections": [s.to_dict() for s in fallback_sections],
            "has_page_numbers": False,
        }

    if not normalized_pages:
        return {"sections": [], "has_page_numbers": False}

    cleaned_pages = strip_repeated_page_noise(normalized_pages)

    sections: list[DocumentSection] = []
    current_section: Optional[DocumentSection] = None
    current_subsection_name: Optional[str] = None
    current_subsection_page: Optional[int] = None
    current_entries: list[tuple[str, Optional[int]]] = []

    def flush_subsection() -> None:
        nonlocal current_entries, current_subsection_page, current_section
        if not current_entries:
            current_subsection_page = None
            return
        is_ref = current_section.is_reference if current_section else False
        blocks = segment_lines_into_blocks(current_entries, is_reference_section=is_ref)
        current_entries = []
        if not blocks:
            current_subsection_page = None
            return
        if current_section is None:
            current_section = DocumentSection(
                section_name="Document Body",
                canonical_name=None,
                is_reference=False,
                page_start=blocks[0].page_number,
            )
        current_section.subsections.append(
            DocumentSubsection(
                name=current_subsection_name,
                blocks=blocks,
                page_start=(
                    current_subsection_page
                    if current_subsection_page is not None
                    else blocks[0].page_number
                ),
            )
        )
        current_subsection_page = None

    def flush_section() -> None:
        nonlocal current_section, current_subsection_name
        flush_subsection()
        if current_section is not None and current_section.subsections:
            sections.append(current_section)
        current_section = None
        current_subsection_name = None

    def _is_wrapped_heading_continuation(candidate: str) -> bool:
        words = candidate.split()
        if not (1 <= len(words) <= 3):
            return False
        if candidate[-1] in (".", ",", ";", "?", "!", ":"):
            return False
        if re.search(r"[\[\]=|$\\]", candidate) or re.search(r"\b\d+\.\d+\b|%", candidate):
            return False
        lower_words = [w.lower().strip(":.,") for w in words]
        if any(w in _SENTENCE_VERB_HINTS for w in lower_words):
            return False
        connectors = {"and", "of", "the", "in", "on", "for", "with", "to", "via", "vs", "&", "or"}
        alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
        if not alpha_words:
            return False
        return all(w[0].isupper() or w.lower() in connectors or w.isupper() for w in alpha_words)

    just_opened_heading_level: Optional[int] = None
    line_stream: list[tuple[str, Optional[int]]] = [
        (raw_line, page.get("page_number"))
        for page in cleaned_pages
        for raw_line in str(page.get("text") or "").splitlines()
    ]

    for stream_idx, (raw_line, page_no) in enumerate(line_stream):
        stripped = raw_line.strip()
        if not stripped:
            just_opened_heading_level = None
            if current_entries:
                current_entries.append(("", page_no))
            continue

        heading = detect_heading_hierarchy(stripped)
        if heading is not None and current_section and current_section.is_reference:
            if heading["canonical_name"] is None and not heading["display_name"].lower().startswith(
                ("appendix", "acknowledg")
            ):
                heading = None

        if (
            heading is not None
            and not heading.get("is_numbered", False)
            and heading["canonical_name"] is None
            and normalize_heading_key(heading["display_name"]) not in _ENDMATTER_HEADINGS
            and not heading["trailing_text"]
            and stream_idx + 1 < len(line_stream)
        ):
            next_stripped = line_stream[stream_idx + 1][0].strip()
            if next_stripped and next_stripped[0].islower():
                heading = None

        if (
            heading is None
            and just_opened_heading_level is not None
            and not current_entries
            and _is_wrapped_heading_continuation(stripped)
        ):
            if just_opened_heading_level == 2 and current_subsection_name:
                current_subsection_name = preserve_heading_display(
                    f"{current_subsection_name} {stripped}"
                )
                just_opened_heading_level = None
                continue
            if just_opened_heading_level == 1 and current_section is not None:
                current_section.section_name = preserve_heading_display(
                    f"{current_section.section_name} {stripped}"
                )
                just_opened_heading_level = None
                continue

        if heading is not None:
            if (
                heading["level"] == 1
                and not heading.get("is_numbered", False)
                and heading["canonical_name"] is None
                and normalize_heading_key(heading["display_name"]) not in _ENDMATTER_HEADINGS
                and current_section is not None
                and current_section.section_name != "Document Body"
                and not (
                    heading["display_name"].isupper() and current_section.section_name.isupper()
                )
            ):
                heading["level"] = 2

            num_tok = heading.get("num_token")
            if (
                num_tok in _LETTER_SUBSECTION_PREDECESSORS
                and current_subsection_name is not None
                and re.match(
                    rf"^{_LETTER_SUBSECTION_PREDECESSORS[num_tok]}[.)]\s",
                    current_subsection_name,
                    re.IGNORECASE,
                )
            ):
                heading["level"] = 2

            if heading["level"] == 1:
                flush_section()
                current_section = DocumentSection(
                    section_name=heading["display_name"],
                    canonical_name=heading["canonical_name"],
                    is_reference=bool(heading["is_reference"]),
                    page_start=page_no,
                )
                current_subsection_name = None
                current_subsection_page = page_no
            else:
                if current_section is None:
                    current_section = DocumentSection(
                        section_name="Document Body",
                        canonical_name=None,
                        is_reference=bool(heading["is_reference"]),
                        page_start=page_no,
                    )
                else:
                    flush_subsection()
                current_subsection_name = heading["display_name"]
                current_subsection_page = page_no

            if heading["trailing_text"]:
                current_entries.append((heading["trailing_text"], page_no))
                just_opened_heading_level = None
            else:
                just_opened_heading_level = int(heading["level"])
            continue

        just_opened_heading_level = None
        if current_subsection_page is None:
            current_subsection_page = page_no
        current_entries.append((stripped, page_no))

    flush_section()

    return {
        "sections": [s.to_dict() for s in sections],
        "has_page_numbers": has_page_numbers,
    }
