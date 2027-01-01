"""Section and subsection heading detection for academic documents."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Optional

# Canonical section keys mapped from common academic aliases (used for backward compatibility
# alongside preserved original headings).
CANONICAL_SECTION_ALIASES: dict[str, set[str]] = {
    "abstract": {"abstract", "summary"},
    "introduction": {"introduction", "overview", "motivation"},
    "background": {"background"},
    "related_work": {"related work", "prior work", "literature review", "related studies"},
    "preliminaries": {"preliminaries", "problem formulation", "definitions"},
    "methods": {
        "methods",
        "method",
        "methodology",
        "materials and methods",
        "materials & methods",
        "experimental methods",
        "system design",
        "architecture",
        "proposed method",
        "approach",
    },
    "experimental_setup": {
        "experimental setup",
        "experiment setup",
        "implementation details",
        "setup",
    },
    "results": {
        "results",
        "findings",
        "experiments",
        "evaluation",
        "experimental results",
    },
    "discussion": {"discussion", "analysis"},
    "limitations": {
        "limitations",
        "threats to validity",
        "drawbacks",
        "scope and limitations",
    },
    "future_work": {
        "future work",
        "future directions",
        "open challenges",
        "conclusions and future work",
    },
    "conclusion": {
        "conclusion",
        "conclusions",
        "discussion and conclusion",
        "concluding remarks",
    },
    "references": {
        "references",
        "bibliography",
        "works cited",
        "literature cited",
    },
}

_ALL_CANONICAL_LOOKUP: dict[str, str] = {
    alias: canonical
    for canonical, aliases in CANONICAL_SECTION_ALIASES.items()
    for alias in aliases
}

_REFERENCE_CANONICALS = {"references"}
_ENDMATTER_HEADINGS = frozenset(
    {
        "appendix",
        "appendices",
        "acknowledgment",
        "acknowledgments",
        "acknowledgement",
        "acknowledgements",
    }
)
_LETTER_SUBSECTION_PREDECESSORS = {"I": "H", "V": "U", "X": "W"}

# Numbered section patterns:
#   "1. Introduction", "2 Methods", "3.1 Dataset", "2.1.3 Ablation",
#   "II. RELATED WORK", "IV-A. Architecture", "A. Experimental Setup"
_NUMBERED_HEADING_RE = re.compile(
    r"^(?P<num>(?:\d+(?:\.\d+)*|[IVX]{1,5}(?:-[A-Z])?|[A-Z]))(?P<sep>[.)](?=\s|[A-Za-z])|\s+)(?P<title>.+)$"
)
_INLINE_HEADING_RE = re.compile(
    r"^(?P<num>(?:\d+(?:\.\d+)*[ \t.)-]*)?)(?P<title>[a-zA-Z][a-zA-Z &\-]{2,40}?)(?::[ \t]*|[ \t]+[-–—][ \t]+)(?P<trailing>.+)$"
)
_TABLE_OR_FIGURE_CAPTION_RE = re.compile(
    r"^(?:table|tab\.|figure|fig\.|algorithm|alg\.)\s*\d+[a-zA-Z]?(?:[:.\s\-–—]|$)",
    re.IGNORECASE,
)
_DISPLAY_MATH_DELIM_RE = re.compile(r"^\s*(?:\$\$|\\\[|\\begin\{(?:equation|align|gather)\*?\})")
_SENTENCE_VERB_HINTS = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "have",
        "has",
        "had",
        "can",
        "could",
        "will",
        "would",
        "should",
        "show",
        "shows",
        "demonstrate",
        "propose",
        "present",
        "observe",
        "found",
        "indicates",
        "suggests",
    }
)
_PAGE_NOISE_RE = re.compile(
    r"^(?:\d{1,4}|page\s+\d+(?:\s+of\s+\d+)?)$",
    re.IGNORECASE,
)


def normalize_heading_key(text: str) -> str:
    """Normalize a heading string solely for canonical alias comparison."""
    cleaned = text.strip()
    cleaned = re.sub(r"^(?:\d+(?:\.\d+)*|[IVX]{1,5}(?:-[A-Z])?)[\s.)-]+", "", cleaned)
    cleaned = re.sub(r"[^a-zA-Z0-9& ]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip().lower()


def preserve_heading_display(raw_heading: str) -> str:
    """Preserve original author heading text while cleaning control bytes and whitespace."""
    cleaned = " ".join(raw_heading.replace("\x00", " ").split()).strip()
    return cleaned[:150]


def format_canonical_fallback(name: str) -> str:
    """Human-readable fallback display title when only a canonical key is available."""
    cleaned = " ".join(name.replace("\x00", " ").replace("_", " ").split()).strip()
    if not cleaned:
        return "Document Body"
    return cleaned.title()[:150] if cleaned.islower() else cleaned[:150]


def strip_repeated_page_noise(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove identical running headers/footers and standalone page numbers on multi-page PDFs."""
    if len(pages) < 3:
        return pages

    edge_counts: Counter[str] = Counter()
    for page in pages:
        lines = [ln.strip() for ln in str(page.get("text") or "").splitlines() if ln.strip()]
        if not lines:
            continue
        for cand in {lines[0], lines[-1]}:
            if len(cand) <= 100:
                edge_counts[cand] += 1

    repeated_edges = {
        line for line, cnt in edge_counts.items() if cnt >= max(3, len(pages) // 2 + 1)
    }

    cleaned_pages: list[dict[str, Any]] = []
    for page in pages:
        lines = str(page.get("text") or "").splitlines()
        kept: list[str] = []
        last_non_empty = len(lines) - 1
        while last_non_empty >= 0 and not lines[last_non_empty].strip():
            last_non_empty -= 1
        first_non_empty = 0
        while first_non_empty < len(lines) and not lines[first_non_empty].strip():
            first_non_empty += 1

        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if idx in (first_non_empty, last_non_empty) and (
                stripped in repeated_edges or _PAGE_NOISE_RE.match(stripped)
            ):
                continue
            kept.append(raw_line)
        cleaned_pages.append({"page_number": page.get("page_number"), "text": "\n".join(kept)})
    return cleaned_pages


def _is_table_line_quick(stripped: str) -> bool:
    if "|" in stripped and stripped.count("|") >= 2:
        return True
    return len(re.findall(r"\S\s{2,}\S", stripped)) >= 2


def is_plausible_heading_title(title: str, numbered: bool) -> bool:
    """Validate that a candidate heading line is not an ordinary body sentence or caption."""
    clean = " ".join(title.split()).strip()
    if not clean or len(clean) < 2 or len(clean) > 120:
        return False
    if _TABLE_OR_FIGURE_CAPTION_RE.match(clean):
        return False
    if re.search(r"[\[\]=|$\\_]", clean) or "http://" in clean or "https://" in clean:
        return False
    if re.search(r"\b\d+\.\d+\b|%", clean):
        return False

    words = clean.split()
    max_words = 12 if numbered else 9
    if len(words) > max_words:
        return False

    if clean[-1] in (".", ",", ";", "?", "!") and not numbered:
        return False
    if clean[-1] in (",", ";", "?"):
        return False

    lower_words = [w.lower().strip(":.,") for w in words]
    if not numbered:
        norm_clean = normalize_heading_key(clean)
        canonical = _ALL_CANONICAL_LOOKUP.get(norm_clean)
        if canonical or norm_clean in _ENDMATTER_HEADINGS:
            return True
        if any(w in _SENTENCE_VERB_HINTS for w in lower_words):
            return False
        connectors = {"and", "of", "the", "in", "on", "for", "with", "to", "via", "vs", "&", "or"}
        alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
        if not alpha_words or len(alpha_words) * 2 < len(words):
            return False
        if all(w.isupper() or w.isdigit() for w in alpha_words):
            return len(alpha_words) <= 8
        if len(words) < 2:
            return False
        capitalized = sum(
            1
            for w in alpha_words
            if w[0].isupper() or w.lower() in connectors or any(ch.isupper() for ch in w[1:])
        )
        first_word = alpha_words[0]
        valid_first = (
            first_word[0].isupper()
            or (len(first_word) >= 2 and any(ch.isupper() for ch in first_word[1:]))
            or (first_word[0].isdigit() and any(ch.isupper() for ch in first_word))
        )
        return capitalized == len(alpha_words) and valid_first

    if clean[0].islower():
        return False
    if clean.endswith(".") and len(words) > 6:
        return False
    if any(w in _SENTENCE_VERB_HINTS for w in lower_words) and len(words) > 5:
        return False
    return True


def detect_heading_hierarchy(line: str) -> Optional[dict[str, Any]]:
    """Detect whether a single stripped line is a section (level 1) or subsection (level 2) heading."""
    stripped = line.replace("\x00", "").strip()
    if not stripped or len(stripped) > 160:
        return None
    if _TABLE_OR_FIGURE_CAPTION_RE.match(stripped) or _is_table_line_quick(stripped):
        return None
    if "|" in stripped or _DISPLAY_MATH_DELIM_RE.match(stripped):
        return None

    # 1. Exact canonical match (standalone unnumbered line)
    norm_exact = normalize_heading_key(stripped)
    if norm_exact in _ALL_CANONICAL_LOOKUP and not re.match(
        r"^(?:\d+(?:\.\d+)*|[IVX]{1,5}(?:-[A-Z])?|[A-Z])[.)\s]", stripped
    ):
        canonical = _ALL_CANONICAL_LOOKUP[norm_exact]
        return {
            "level": 1,
            "display_name": preserve_heading_display(stripped),
            "canonical_name": canonical,
            "is_reference": canonical in _REFERENCE_CANONICALS,
            "trailing_text": "",
        }

    # 2. Inline heading with colon or spaced dash ("Abstract: ...", "1. Methods — ...")
    inline_match = _INLINE_HEADING_RE.match(stripped)
    if inline_match:
        prefix_num = (inline_match.group("num") or "").strip()
        raw_title = inline_match.group("title").strip()
        norm_title = normalize_heading_key(raw_title)
        if norm_title in _ALL_CANONICAL_LOOKUP:
            canonical = _ALL_CANONICAL_LOOKUP[norm_title]
            level = 2 if "." in prefix_num.rstrip(".") else 1
            display = preserve_heading_display(f"{prefix_num} {raw_title}".strip())
            return {
                "level": level,
                "display_name": display,
                "canonical_name": canonical,
                "is_reference": canonical in _REFERENCE_CANONICALS,
                "trailing_text": inline_match.group("trailing").strip(),
            }

    # 3. Numbered, Roman, or lettered headings
    num_match = _NUMBERED_HEADING_RE.match(stripped)
    if num_match:
        num_token = num_match.group("num")
        sep = num_match.group("sep")
        title_part = num_match.group("title").strip()

        is_single_letter = len(num_token) == 1 and num_token.isalpha()
        is_roman = bool(re.fullmatch(r"[IVX]{1,5}(?:-[A-Z])?", num_token))
        canonical = _ALL_CANONICAL_LOOKUP.get(normalize_heading_key(title_part))
        if (is_single_letter or is_roman) and sep.isspace():
            if num_token == "I":
                if not (title_part.isupper() or canonical is not None):
                    return None
            elif is_single_letter:
                return None
            elif not title_part.isupper():
                return None

        if num_token.isdigit() and int(num_token) > 30:
            return None

        if is_plausible_heading_title(title_part, numbered=True):
            is_roman_single = num_token in ("I", "V", "X")
            lower_title_words = [w.lower().strip(":.,") for w in title_part.split()]
            if (
                is_roman_single
                and not title_part.isupper()
                and canonical is None
                and any(w in _SENTENCE_VERB_HINTS for w in lower_title_words)
            ):
                return None
            # Single-letter Roman numerals (I., V., X.) default to level 1 (top-level);
            # parse_structured_document promotes them only in contiguous letter sequences (H->I).
            is_subsection = (
                "." in num_token
                or "-" in num_token
                or (is_single_letter and not is_roman_single and sep in (".", ")"))
            )
            return {
                "level": 2 if is_subsection else 1,
                "display_name": preserve_heading_display(stripped),
                "canonical_name": canonical,
                "is_reference": (canonical in _REFERENCE_CANONICALS) if canonical else False,
                "is_numbered": True,
                "num_token": num_token,
                "trailing_text": "",
            }

    # 4. Standalone unnumbered title-case, biomedical, or ALL-CAPS academic heading
    if is_plausible_heading_title(stripped, numbered=False):
        canonical = _ALL_CANONICAL_LOOKUP.get(norm_exact)
        return {
            "level": 1,
            "display_name": preserve_heading_display(stripped),
            "canonical_name": canonical,
            "is_reference": (canonical in _REFERENCE_CANONICALS) if canonical else False,
            "is_numbered": False,
            "num_token": "",
            "trailing_text": "",
        }

    return None
