"""Coordinate-aware PDF text extraction preserving pages, columns, and mixed layouts."""

from __future__ import annotations

import io
import re
from typing import Any

from pypdf import PdfReader

_PAGE_TAIL_RE = re.compile(r"^(?:page\s*)?\d{1,4}$", re.IGNORECASE)


def extract_page_text_column_aware(page: Any) -> str:
    """Extract text from a pypdf PageObject, de-interleaving genuine two-column layouts.

    Uses pypdf visitor_text (x, y) coordinates to reorder multi-column prose while
    preserving single-column pages, spanning headers/titles, mid-page wide tables,
    unequal column tails, and fallback extract_text() behavior.
    """
    fallback_text = (page.extract_text() or "").replace("\x00", "").strip()
    if not fallback_text:
        return ""

    try:
        page_width = float(page.mediabox.width or 612.0)
    except Exception:  # noqa: BLE001
        return fallback_text

    if page_width <= 0:
        return fallback_text

    spans: list[tuple[float, float, str]] = []

    def _visitor(text: str, cm: Any, tm: Any, font_dict: Any, font_size: Any) -> None:
        if not text or not text.strip():
            return
        try:
            x = float(tm[4])
            y = float(tm[5])
        except Exception:  # noqa: BLE001
            return
        spans.append((x, y, text.strip()))

    try:
        page.extract_text(visitor_text=_visitor)
    except Exception:  # noqa: BLE001
        return fallback_text

    if len(spans) < 8:
        return fallback_text

    rows_by_y: dict[int, list[tuple[float, str]]] = {}
    for x, y, txt in spans:
        y_bucket = round(y / 3.0)
        rows_by_y.setdefault(y_bucket, []).append((x, txt))

    sorted_ys = sorted(rows_by_y.keys(), reverse=True)
    mid_x = page_width * 0.50
    left_limit = page_width * 0.46
    right_start = page_width * 0.51

    two_col_row_indices: list[int] = []
    multi_cell_table_rows = 0
    row_records: list[
        tuple[int, list[tuple[float, str]], list[tuple[float, str]], list[tuple[float, str]]]
    ] = []

    for idx, y_key in enumerate(sorted_ys):
        row_spans = sorted(rows_by_y[y_key], key=lambda item: item[0])
        if len(row_spans) >= 4:
            multi_cell_table_rows += 1
        left_parts = [(x, t) for x, t in row_spans if x < mid_x]
        right_parts = [(x, t) for x, t in row_spans if x >= mid_x]
        row_records.append((idx, row_spans, left_parts, right_parts))
        if (
            left_parts
            and right_parts
            and left_parts[-1][0] < left_limit
            and right_parts[0][0] > right_start
            and len(row_spans) <= 3
        ):
            two_col_row_indices.append(idx)

    # Trigger column reordering only when genuine two-column prose bands exist
    if len(two_col_row_indices) < 4 or multi_cell_table_rows > len(two_col_row_indices):
        return fallback_text

    left_xs = sorted(row_records[i][2][0][0] for i in two_col_row_indices if row_records[i][2])
    right_xs = sorted(row_records[i][3][0][0] for i in two_col_row_indices if row_records[i][3])
    left_anchor_x = left_xs[len(left_xs) // 2] if left_xs else 0.0
    right_anchor_x = right_xs[len(right_xs) // 2] if right_xs else mid_x

    # Skip isolated top running-header pairs sitting above a centered Title/Abstract banner
    body_start_pos = 0
    while body_start_pos + 1 < len(two_col_row_indices) and body_start_pos < 2:
        cur_idx = two_col_row_indices[body_start_pos]
        nxt_idx = two_col_row_indices[body_start_pos + 1]
        has_centered_between = any(
            not row_records[k][3]
            and row_records[k][2]
            and row_records[k][2][0][0] > left_anchor_x + 55.0
            for k in range(cur_idx + 1, nxt_idx)
        )
        if has_centered_between:
            body_start_pos += 1
        else:
            break

    first_two_col = two_col_row_indices[body_start_pos]
    last_two_col = two_col_row_indices[-1]

    ordered: list[str] = []
    left_buf: list[str] = []
    right_buf: list[str] = []
    tail_broken_to_bottom = False

    def flush_column_band() -> None:
        if left_buf:
            ordered.extend(left_buf)
            left_buf.clear()
        if right_buf:
            ordered.extend(right_buf)
            right_buf.clear()

    for idx, row_spans, left_parts, right_parts in row_records:
        left_str = " ".join(t for _, t in left_parts).strip()
        right_str = " ".join(t for _, t in right_parts).strip()
        combined = " ".join(t for _, t in row_spans).strip()

        if idx < first_two_col:
            if combined:
                ordered.append(combined)
            continue

        if idx > last_two_col:
            is_page_num = bool(_PAGE_TAIL_RE.fullmatch(combined))
            if not tail_broken_to_bottom and not is_page_num and len(row_spans) < 4:
                if left_parts and not right_parts and abs(left_parts[0][0] - left_anchor_x) <= 36.0:
                    left_buf.append(left_str)
                    continue
                if (
                    right_parts
                    and not left_parts
                    and abs(right_parts[0][0] - right_anchor_x) <= 36.0
                ):
                    right_buf.append(right_str)
                    continue
            tail_broken_to_bottom = True
            flush_column_band()
            if combined:
                ordered.append(combined)
            continue

        # Inside two-column body: flush band around wide multi-cell spanning tables
        if len(row_spans) >= 4:
            flush_column_band()
            if combined:
                ordered.append(combined)
            continue

        if left_str:
            left_buf.append(left_str)
        if right_str:
            right_buf.append(right_str)

    flush_column_band()
    return "\n".join(ordered).strip() or fallback_text


def extract_pdf_pages(pdf_bytes: bytes, max_pages: int = 40) -> list[dict[str, Any]]:
    """Extract non-empty PDF page texts with 1-indexed page numbers up to max_pages."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[dict[str, Any]] = []
    for idx, page in enumerate(reader.pages):
        if idx >= max_pages:
            break
        text = extract_page_text_column_aware(page)
        if text.strip():
            pages.append({"page_number": idx + 1, "text": text.strip()})
    return pages


def extract_pdf_text(pdf_bytes: bytes, max_pages: int = 40) -> str:
    """Extract full PDF text joined across pages while preserving layout order."""
    pages = extract_pdf_pages(pdf_bytes, max_pages=max_pages)
    return "\n\n".join(p["text"] for p in pages).strip()
