from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

import pymupdf

from rag_ingest.loaders.pdf_images import PDFImageExtractor, PDFImageItem
from rag_ingest.models import (
    Block,
    ParsedDoc,
    ParseMeta,
    ParseWarning,
    StructureContext,
)
from rag_ingest.ocr import OcrEngine


@dataclass(frozen=True)
class _TextLine:
    block_no: int
    text: str
    size: float
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class _TextBlock:
    page: int
    text: str
    size: float
    bbox: tuple[float, float, float, float]
    source_kind: str = "native"


@dataclass(frozen=True)
class _TableBlock:
    page: int
    content: list[list[str]]
    bbox: tuple[float, float, float, float]


PageItem = _TextBlock | _TableBlock | PDFImageItem


def _extract_lines(page: pymupdf.Page) -> list[_TextLine]:
    data = page.get_text("dict")
    lines: list[_TextLine] = []

    for block_no, block in enumerate(data.get("blocks", [])):
        for line in block.get("lines", []):
            spans = [
                span
                for span in line.get("spans", [])
                if str(span.get("text", "")).strip()
            ]
            if not spans:
                continue

            text = "".join(
                str(span.get("text", ""))
                for span in spans
            ).strip()

            if not text:
                continue

            size = max(float(span.get("size", 0.0)) for span in spans)
            raw_bbox = line.get("bbox", (0, 0, 0, 0))
            bbox = tuple(float(value) for value in raw_bbox)

            lines.append(
                _TextLine(
                    block_no=block_no,
                    text=text,
                    size=size,
                    bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                )
            )

    return lines


def _group_text_blocks(
    lines: list[_TextLine],
    *,
    page_number: int,
) -> list[_TextBlock]:
    grouped: dict[int, list[_TextLine]] = {}

    for line in lines:
        grouped.setdefault(line.block_no, []).append(line)

    blocks: list[_TextBlock] = []

    for block_lines in grouped.values():
        ordered_lines = sorted(
            block_lines,
            key=lambda line: (line.bbox[1], line.bbox[0]),
        )
        text = "\n".join(line.text for line in ordered_lines).strip()
        if not text:
            continue

        blocks.append(
            _TextBlock(
                page=page_number,
                text=text,
                size=max(line.size for line in ordered_lines),
                bbox=(
                    min(line.bbox[0] for line in ordered_lines),
                    min(line.bbox[1] for line in ordered_lines),
                    max(line.bbox[2] for line in ordered_lines),
                    max(line.bbox[3] for line in ordered_lines),
                ),
            )
        )

    return blocks


def _weighted_median_size(lines: list[_TextLine]) -> float:
    counts: Counter[float] = Counter()

    for line in lines:
        counts[round(line.size, 1)] += len(line.text)

    total = sum(counts.values())
    if total == 0:
        return 0.0

    threshold = total / 2
    accumulated = 0

    for size, count in sorted(counts.items()):
        accumulated += count
        if accumulated >= threshold:
            return size

    return sorted(counts)[-1]


def _looks_like_heading(value: str) -> bool:
    """过滤营销数字、单字装饰和过长段落，避免误判标题。"""
    text = value.strip()
    if not text or "\n" in text or len(text) > 60:
        return False

    alnum = [char for char in text if char.isalnum()]
    return len(alnum) >= 2 and any(char.isalpha() for char in text)


def _is_text_fragment(value: str) -> bool:
    text = value.strip()
    return 0 < len(text) <= 2 and "\n" not in text


def _fragment_order(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
    *,
    tolerance: float = 3.0,
    max_gap: float = 25.0,
) -> bool:
    ax0, ay0, ax1, ay1 = first
    bx0, by0, bx1, by1 = second

    horizontal = (
        abs(ay0 - by0) <= tolerance
        and 0 <= bx0 - ax1 <= max_gap
    )
    vertical = (
        abs(ax0 - bx0) <= tolerance
        and 0 <= by0 - ay1 <= max_gap
    )
    return horizontal or vertical


def _consolidate_page_items(
    items: list[PageItem],
) -> tuple[list[PageItem], int]:
    merged: list[PageItem] = []

    for item in items:
        previous = merged[-1] if merged else None

        if (
            isinstance(previous, _TextBlock)
            and isinstance(item, _TextBlock)
            and len(previous.text) <= 20
            and "\n" not in previous.text
            and _is_text_fragment(item.text)
            and _fragment_order(previous.bbox, item.bbox)
        ):
            merged[-1] = _TextBlock(
                page=previous.page,
                text=f"{previous.text}{item.text}",
                size=max(previous.size, item.size),
                bbox=(
                    min(previous.bbox[0], item.bbox[0]),
                    min(previous.bbox[1], item.bbox[1]),
                    max(previous.bbox[2], item.bbox[2]),
                    max(previous.bbox[3], item.bbox[3]),
                ),
                source_kind=previous.source_kind,
            )
            continue

        merged.append(item)

    kept: list[PageItem] = []
    dropped = 0

    for item in merged:
        if isinstance(item, _TextBlock) and _is_text_fragment(item.text):
            dropped += 1
            continue
        kept.append(item)

    return kept, dropped


def _clean_cell(value: object) -> str:
    return " ".join(str(value or "").split())


def _clean_ocr_text(value: str) -> str:
    lines = [" ".join(line.split()) for line in value.splitlines()]
    return "\n".join(line for line in lines if line)


def _extract_tables(
    page: pymupdf.Page,
    *,
    page_number: int,
    min_rows: int,
    min_cols: int,
) -> tuple[list[_TableBlock], int, str | None]:
    if not hasattr(page, "find_tables"):
        return [], 0, "当前 PyMuPDF 版本没有 find_tables"

    try:
        found = page.find_tables()
        candidates = list(getattr(found, "tables", found or []))
    except Exception as exc:
        return [], 0, f"{type(exc).__name__}: {exc}"

    tables: list[_TableBlock] = []
    dropped = 0

    for candidate in candidates:
        raw_rows = candidate.extract() or []
        rows = [
            [_clean_cell(cell) for cell in row]
            for row in raw_rows
            if row is not None
        ]

        if not rows:
            dropped += 1
            continue

        width = max(len(row) for row in rows)
        if len(rows) < min_rows or width < min_cols:
            dropped += 1
            continue

        if not any(cell for row in rows for cell in row):
            dropped += 1
            continue

        normalized = [
            row + [""] * (width - len(row))
            for row in rows
        ]
        raw_bbox = candidate.bbox
        bbox = tuple(float(value) for value in raw_bbox)

        tables.append(
            _TableBlock(
                page=page_number,
                content=normalized,
                bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
            )
        )

    return tables, dropped, None


def _intersection_area(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _overlaps_table(
    text_bbox: tuple[float, float, float, float],
    table_boxes: list[tuple[float, float, float, float]],
) -> bool:
    text_area = max(
        1e-6,
        (text_bbox[2] - text_bbox[0]) * (text_bbox[3] - text_bbox[1]),
    )

    for table_box in table_boxes:
        overlap = _intersection_area(text_bbox, table_box)
        if overlap / text_area >= 0.5:
            return True

    return False


def _reading_order_key(
    item: PageItem,
    *,
    page_width: float,
    page_height: float,
) -> tuple[int, int, float, float]:
    """为普通页面和超宽双页生成稳定的阅读顺序键。"""
    x0, y0, x1, y1 = item.bbox
    page_height = max(page_height, 1.0)
    page_ratio = page_width / page_height

    if page_ratio < 2.2:
        return (0, 0, y0, x0)

    midpoint = page_width / 2
    item_width = max(0.0, x1 - x0)
    center_y = (y0 + y1) / 2
    crosses_midpoint = x0 < midpoint < x1

    if crosses_midpoint and item_width >= page_width * 0.55:
        if center_y > page_height * 0.65:
            return (2, 0, y0, x0)
        return (0, 0, y0, x0)

    column = 0 if (x0 + x1) / 2 < midpoint else 1
    return (1, column, y0, x0)


def _looks_scanned(
    page: pymupdf.Page,
    text_blocks: list[_TextBlock],
    *,
    max_text_density: float,
) -> bool:
    area_in2 = max(
        1e-6,
        abs(page.rect.width * page.rect.height) / 5184.0,
    )
    chars = sum(len(block.text) for block in text_blocks)

    if chars / area_in2 >= max_text_density:
        return False

    try:
        if page.get_image_info():
            return True
    except Exception:
        pass

    try:
        return bool(page.get_drawings())
    except Exception:
        return False


class PDFLoader:
    """提取 PDF 原生文字、标题、表格和图片，并恢复阅读顺序。"""

    def __init__(
        self,
        output_root: Path,
        *,
        min_image_px: int = 96,
        min_table_rows: int = 2,
        min_table_cols: int = 2,
        ocr: OcrEngine | None = None,
        ocr_dpi: int = 150,
        ocr_max_pages: int = 20,
        scanned_max_density: float = 0.5,
    ) -> None:
        self.output_root = output_root.resolve()
        self.min_image_px = min_image_px
        self.min_table_rows = min_table_rows
        self.min_table_cols = min_table_cols
        self.ocr = ocr
        self.ocr_dpi = ocr_dpi
        self.ocr_max_pages = ocr_max_pages
        self.scanned_max_density = scanned_max_density

    def load(
        self,
        path: Path,
        *,
        doc_id: str,
        source_path: str | None = None,
    ) -> ParsedDoc:
        source_ref = source_path or path.name
        pdf = pymupdf.open(path)

        try:
            page_lines = [_extract_lines(page) for page in pdf]
            all_lines = [line for lines in page_lines for line in lines]
            body_size = _weighted_median_size(all_lines)
            heading_threshold = body_size * 1.45

            text_blocks_by_page: list[list[_TextBlock]] = []
            all_text_blocks: list[_TextBlock] = []

            for page_number, lines in enumerate(page_lines, start=1):
                text_blocks = _group_text_blocks(
                    lines,
                    page_number=page_number,
                )
                text_blocks_by_page.append(text_blocks)
                all_text_blocks.extend(text_blocks)

            heading_sizes = sorted(
                {
                    round(block.size, 1)
                    for block in all_text_blocks
                    if heading_threshold > 0
                    and block.size >= heading_threshold
                    and _looks_like_heading(block.text)
                },
                reverse=True,
            )

            warnings: list[ParseWarning] = []
            scanned_pages: list[int] = []
            ocr_pages: list[int] = []
            ocr_attempts = 0
            dropped_table_candidates = 0
            dropped_text_fragments = 0

            image_extraction = PDFImageExtractor(
                self.output_root,
                min_image_px=self.min_image_px,
            ).extract(
                pdf,
                doc_id=doc_id,
                source_path=source_ref,
            )
            warnings.extend(image_extraction.warnings)

            images_by_page: dict[int, list[PDFImageItem]] = {}
            for image_item in image_extraction.items:
                images_by_page.setdefault(image_item.page, []).append(image_item)

            heading_stack: list[str] = []
            blocks: list[Block] = []

            for page_number, page in enumerate(pdf, start=1):
                page_text_blocks = list(text_blocks_by_page[page_number - 1])
                ocr_replaced_text = False

                if _looks_scanned(
                    page,
                    page_text_blocks,
                    max_text_density=self.scanned_max_density,
                ):
                    scanned_pages.append(page_number)

                    if self.ocr is None:
                        warnings.append(
                            ParseWarning(
                                code="PDF_SCANNED_PAGE_UNHANDLED",
                                message=(
                                    f"第 {page_number} 页文本层过少，"
                                    "可能是扫描页；当前未配置 OCR"
                                ),
                                page=page_number,
                            )
                        )
                    elif ocr_attempts >= self.ocr_max_pages:
                        warnings.append(
                            ParseWarning(
                                code="PDF_OCR_LIMIT_REACHED",
                                message=(
                                    f"第 {page_number} 页需要 OCR，"
                                    f"但已达到上限 {self.ocr_max_pages} 页"
                                ),
                                page=page_number,
                            )
                        )
                    else:
                        ocr_attempts += 1
                        try:
                            pixmap = page.get_pixmap(dpi=self.ocr_dpi)
                            image_bytes = pixmap.tobytes(
                                "jpeg",
                                jpg_quality=85,
                            )
                            raw_text = self.ocr.read_image(
                                image_bytes,
                                "image/jpeg",
                            )
                        except Exception as exc:
                            warnings.append(
                                ParseWarning(
                                    code="PDF_OCR_FAILED",
                                    message=(
                                        f"第 {page_number} 页 OCR 失败: "
                                        f"{type(exc).__name__}: {exc}"
                                    ),
                                    page=page_number,
                                )
                            )
                        else:
                            ocr_text = _clean_ocr_text(str(raw_text or ""))
                            if ocr_text:
                                page_text_blocks = [
                                    _TextBlock(
                                        page=page_number,
                                        text=ocr_text,
                                        size=0.0,
                                        bbox=(
                                            float(page.rect.x0),
                                            float(page.rect.y0),
                                            float(page.rect.x1),
                                            float(page.rect.y1),
                                        ),
                                        source_kind="ocr",
                                    )
                                ]
                                ocr_pages.append(page_number)
                                ocr_replaced_text = True
                                warnings.append(
                                    ParseWarning(
                                        code="PDF_OCR_APPLIED",
                                        message=(
                                            f"第 {page_number} 页由 OCR 识别，"
                                            "内容不是文本层原文，需抽查关键数字"
                                        ),
                                        page=page_number,
                                    )
                                )
                            else:
                                warnings.append(
                                    ParseWarning(
                                        code="PDF_OCR_EMPTY",
                                        message=(
                                            f"第 {page_number} 页 OCR 未识别出文字"
                                        ),
                                        page=page_number,
                                    )
                                )

                if ocr_replaced_text:
                    table_blocks: list[_TableBlock] = []
                    page_dropped = 0
                    table_error = None
                else:
                    table_blocks, page_dropped, table_error = _extract_tables(
                        page,
                        page_number=page_number,
                        min_rows=self.min_table_rows,
                        min_cols=self.min_table_cols,
                    )
                    dropped_table_candidates += page_dropped

                if table_error:
                    warnings.append(
                        ParseWarning(
                            code="PDF_TABLE_DETECTION_FAILED",
                            message=(
                                f"第 {page_number} 页表格识别失败: {table_error}"
                            ),
                            page=page_number,
                        )
                    )

                table_boxes = [table.bbox for table in table_blocks]
                if table_boxes:
                    page_text_blocks = [
                        text_block
                        for text_block in page_text_blocks
                        if not _overlaps_table(text_block.bbox, table_boxes)
                    ]

                page_items: list[PageItem] = [
                    *page_text_blocks,
                    *table_blocks,
                    *images_by_page.get(page_number, []),
                ]
                page_items.sort(
                    key=lambda item: _reading_order_key(
                        item,
                        page_width=float(page.rect.width),
                        page_height=float(page.rect.height),
                    )
                )
                page_items, page_dropped_fragments = (
                    _consolidate_page_items(page_items)
                )
                dropped_text_fragments += page_dropped_fragments

                for item in page_items:
                    if isinstance(item, _TextBlock):
                        is_heading = (
                            heading_threshold > 0
                            and item.size >= heading_threshold
                            and _looks_like_heading(item.text)
                        )

                        if is_heading:
                            rounded_size = round(item.size, 1)
                            rank = heading_sizes.index(rounded_size)
                            level = min(rank + 1, 3)
                            heading_stack = heading_stack[: level - 1]
                            heading_stack.append(item.text)
                            role = "heading"
                        else:
                            role = "body"

                        blocks.append(
                            Block(
                                block_id=f"{doc_id}#b-{len(blocks):04d}",
                                order=len(blocks),
                                type="text",
                                source_kind=item.source_kind,
                                content=item.text,
                                page=item.page,
                                structure=StructureContext(
                                    role=role,
                                    heading_path=list(heading_stack),
                                ),
                            )
                        )

                    elif isinstance(item, _TableBlock):
                        blocks.append(
                            Block(
                                block_id=f"{doc_id}#b-{len(blocks):04d}",
                                order=len(blocks),
                                type="table",
                                source_kind="native",
                                content=item.content,
                                page=item.page,
                                structure=StructureContext(
                                    role="body",
                                    heading_path=list(heading_stack),
                                ),
                            )
                        )

                    else:
                        blocks.append(
                            Block(
                                block_id=f"{doc_id}#b-{len(blocks):04d}",
                                order=len(blocks),
                                type="image",
                                source_kind="caption",
                                asset_path=item.asset.path,
                                caption=None,
                                page=item.page,
                                structure=StructureContext(
                                    role="body",
                                    heading_path=list(heading_stack),
                                ),
                            )
                        )

            raw_metadata = pdf.metadata or {}
            metadata: dict[str, object] = {
                "page_count": pdf.page_count,
                "pdf_scanned_pages": scanned_pages,
                "pdf_ocr_pages": ocr_pages,
                "pdf_table_candidates_dropped": dropped_table_candidates,
                "pdf_text_fragments_dropped": dropped_text_fragments,
            }

            if dropped_text_fragments:
                warnings.append(
                    ParseWarning(
                        code="PDF_TEXT_FRAGMENTS_DROPPED",
                        message=(
                            "有 "
                            f"{dropped_text_fragments} 个无法可靠恢复顺序的"
                            "短文本碎片已丢弃"
                        ),
                    )
                )

            for key in ("title", "author", "subject", "creator", "producer"):
                value = raw_metadata.get(key)
                if value:
                    metadata[f"pdf_{key}"] = str(value)

            metadata_title = str(raw_metadata.get("title") or "").strip()
            first_heading = next(
                (
                    str(block.content)
                    for block in blocks
                    if block.structure.role == "heading"
                ),
                "",
            )
            title = metadata_title or first_heading or path.stem or "Untitled"

            return ParsedDoc(
                doc_id=doc_id,
                source_path=source_ref,
                doc_type="pdf",
                title=title,
                metadata=metadata,
                blocks=blocks,
                assets=image_extraction.assets,
                parse_meta=ParseMeta(warnings=warnings),
            )
        finally:
            pdf.close()
