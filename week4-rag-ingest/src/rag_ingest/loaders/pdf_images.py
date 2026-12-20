from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

import pymupdf

from rag_ingest.naming import safe_segment
from rag_ingest.models import Asset, ParseWarning


@dataclass(frozen=True)
class PDFImageItem:
    page: int
    bbox: tuple[float, float, float, float]
    asset: Asset


@dataclass
class PDFImageExtraction:
    items: list[PDFImageItem]
    assets: list[Asset]
    warnings: list[ParseWarning]


def _safe_ext(value: object) -> str:
    ext = str(value or "").lower().lstrip(".")
    if re.fullmatch(r"[a-z0-9]{1,8}", ext):
        return ext
    return "img"


def _write_atomic(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.part")

    try:
        temp.write_bytes(payload)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


class PDFImageExtractor:
    """从 PDF 页面中提取内嵌图片并写入 assets/。"""

    def __init__(
            self,
            output_root: Path,
            *,
            min_image_px: int = 96,
    ) -> None:
        self.output_root = output_root.resolve()
        self.min_image_px = min_image_px

    def extract(
            self,
            pdf: pymupdf.Document,
            *,
            doc_id: str,
            source_path: str,
    ) -> PDFImageExtraction:
        items: list[PDFImageItem] = []
        assets: list[Asset] = []
        warnings: list[ParseWarning] = []

        assets_by_digest: dict[str, Asset] = {}
        document_dir = safe_segment(doc_id)

        for page_number, page in enumerate(pdf, start=1):
            page_data = page.get_text("dict")
            skipped_small = 0
            invalid_payloads = 0

            for block in page_data.get("blocks", []):
                if block.get("type") != 1:
                    continue

                width = int(block.get("width") or 0)
                height = int(block.get("height") or 0)

                if (
                        width < self.min_image_px
                        or height < self.min_image_px
                ):
                    skipped_small += 1
                    continue

                payload = block.get("image")
                if not isinstance(payload, bytes) or not payload:
                    invalid_payloads += 1
                    continue

                digest = sha256(payload).hexdigest()
                asset = assets_by_digest.get(digest)

                if asset is None:
                    index = len(assets)
                    suffix = _safe_ext(block.get("ext"))
                    asset_path = (
                        f"assets/{document_dir}/"
                        f"pdf_img_{index:04d}.{suffix}"
                    )
                    target = self.output_root / asset_path

                    try:
                        _write_atomic(target, payload)
                    except OSError as exc:
                        warnings.append(
                            ParseWarning(
                                code="PDF_IMAGE_WRITE_FAILED",
                                message=(
                                    f"第 {page_number} 页图片写入失败: "
                                    f"{type(exc).__name__}: {exc}"
                                ),
                                page=page_number,
                            )
                        )
                        continue

                    asset = Asset(
                        asset_id=f"{doc_id}#a-{index:04d}",
                        type="image",
                        path=asset_path,
                        source_uri=(
                            f"{source_path}#page={page_number}"
                            f"&image={digest[:12]}"
                        ),
                    )
                    assets_by_digest[digest] = asset
                    assets.append(asset)

                bbox_values = block.get("bbox") or (0, 0, 0, 0)
                bbox = tuple(float(value) for value in bbox_values)

                items.append(
                    PDFImageItem(
                        page=page_number,
                        bbox=(
                            bbox[0],
                            bbox[1],
                            bbox[2],
                            bbox[3],
                        ),
                        asset=asset,
                    )
                )

            if skipped_small:
                warnings.append(
                    ParseWarning(
                        code="PDF_SMALL_IMAGES_SKIPPED",
                        message=(
                            f"第 {page_number} 页跳过 {skipped_small} 张"
                            f"小于 {self.min_image_px}px 的装饰图片"
                        ),
                        page=page_number,
                    )
                )

            if invalid_payloads:
                warnings.append(
                    ParseWarning(
                        code="PDF_IMAGE_PAYLOAD_INVALID",
                        message=(
                            f"第 {page_number} 页有 {invalid_payloads} 张图片"
                            "缺少二进制内容"
                        ),
                        page=page_number,
                    )
                )

        return PDFImageExtraction(
            items=items,
            assets=assets,
            warnings=warnings,
        )
