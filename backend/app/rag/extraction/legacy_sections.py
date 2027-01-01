"""Legacy regex-based academic section extraction for flat-text compatibility."""

from __future__ import annotations

import re
from typing import Dict, Optional

SECTION_ALIASES = {
    "abstract": {
        "abstract",
        "summary",
    },
    "introduction": {
        "introduction",
        "background",
        "overview",
        "motivation",
    },
    "related_work": {
        "related work",
        "prior work",
        "literature review",
    },
    "preliminaries": {
        "preliminaries",
        "problem formulation",
        "definitions",
    },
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
    "results": {
        "results",
        "findings",
        "experiments",
        "evaluation",
        "experimental results",
    },
    "discussion": {
        "discussion",
        "analysis",
    },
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
    },
}


def normalize_heading(text: str) -> str:
    """Normalize a possible section heading."""
    cleaned = text.strip()
    cleaned = re.sub(r"^\d+(?:\.\d+)*[\s.)-]+", "", cleaned)
    cleaned = re.sub(r"[^a-zA-Z0-9& ]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip().lower()


def detect_section_heading(line: str) -> tuple[Optional[str], str]:
    """Return (canonical_section_name, trailing_content) for a recognized heading."""
    normalized = normalize_heading(line)

    for section_name, aliases in SECTION_ALIASES.items():
        if normalized in aliases:
            return section_name, ""

    match = re.match(
        r"^(\d+(?:\.\d+)*[ \t.)-]*)?([a-zA-Z &]{3,30}?)(?::[ \t]*|[ \t]+[-–—][ \t]+)(.*)$",
        line,
    )
    if match:
        norm_prefix = normalize_heading(match.group(2))
        for section_name, aliases in SECTION_ALIASES.items():
            if norm_prefix in aliases:
                return section_name, match.group(3).strip()

    return None, ""


def extract_sections(raw_text: str) -> Dict[str, str]:
    """Extract canonical academic paper sections from raw PDF text."""
    sections: Dict[str, str] = {}
    current_section: Optional[str] = None
    current_lines: list[str] = []

    def save_current_section() -> None:
        if current_section is None:
            return
        content = "\n".join(current_lines).replace("\x00", "").strip()
        if content:
            if current_section in sections:
                sections[current_section] += "\n" + content
            else:
                sections[current_section] = content

    clean_raw = (raw_text or "").replace("\x00", "")
    for line in clean_raw.splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            if current_section is not None:
                current_lines.append("")
            continue

        detected_section, trailing_text = detect_section_heading(stripped_line)
        if detected_section is not None:
            save_current_section()
            current_section = detected_section
            current_lines = [trailing_text] if trailing_text else []
            continue

        if current_section is not None:
            current_lines.append(stripped_line)

    save_current_section()
    return sections
