from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_ingest.models import (
    Asset,
    Block,
    ParsedDoc,
    ParseWarning,
)

IMAGE_PATH = "assets/demo/figure_001.png"


def text_block(*, order: int, block_id: str) -> Block:
    return Block(
        block_id=block_id,
        order=order,
        type="text",
        source_kind="native",
        content="液压系统正文内容。",
    )


def image_block(
        *,
        order: int,
        block_id: str = "b-image",
        page: int | None = None,
) -> Block:
    return Block(
        block_id=block_id,
        order=order,
        type="image",
        source_kind="caption",
        asset_path=IMAGE_PATH,
        caption="液压系统结构示意图。",
        page=page,
    )


def image_asset(
        *,
        asset_id: str = "a-image",
        page: int | None = None,
) -> Asset:
    return Asset(
        asset_id=asset_id,
        type="image",
        path=IMAGE_PATH,
        page=page,
    )


def build_document(
        *,
        blocks: list[Block] | None = None,
        assets: list[Asset] | None = None,
) -> ParsedDoc:
    return ParsedDoc(
        doc_id="doc-001",
        source_path="raw/demo.md",
        doc_type="markdown",
        title="解析契约测试文档",
        metadata={"source": "local"},
        blocks=blocks if blocks is not None else [],
        assets=assets if assets is not None else [],
    )


def test_valid_document_round_trips_through_json() -> None:
    document = build_document(
        blocks=[
            text_block(order=0, block_id="b-text"),
            image_block(order=1),
        ],
        assets=[image_asset()],
    )
    document.parse_meta.warnings.append(
        ParseWarning(
            code="REMOTE_IMAGE_SLOW",
            message="远程图片下载耗时较长",
        )
    )

    json_text = document.model_dump_json(exclude_none=True)
    restored = ParsedDoc.model_validate_json(json_text)

    assert restored == document


def test_document_rejects_duplicate_block_ids() -> None:
    with pytest.raises(ValidationError, match="block_id 不能重复"):
        build_document(
            blocks=[
                text_block(order=0, block_id="b-duplicate"),
                text_block(order=1, block_id="b-duplicate"),
            ]
        )


def test_document_requires_contiguous_block_order() -> None:
    with pytest.raises(ValidationError, match="从 0 开始连续排列"):
        build_document(
            blocks=[
                text_block(order=0, block_id="b-zero"),
                text_block(order=2, block_id="b-two"),
            ]
        )


def test_document_rejects_dangling_asset_reference() -> None:
    with pytest.raises(ValidationError, match="不存在的 asset_path"):
        build_document(
            blocks=[image_block(order=0)],
            assets=[],
        )


def test_document_rejects_unreferenced_image_asset() -> None:
    with pytest.raises(ValidationError, match="没有被任何 image Block 引用"):
        build_document(
            blocks=[text_block(order=0, block_id="b-text")],
            assets=[image_asset()],
        )


def test_document_rejects_image_page_mismatch() -> None:
    with pytest.raises(ValidationError, match="页码不一致"):
        build_document(
            blocks=[image_block(order=0, page=4)],
            assets=[image_asset(page=3)],
        )


def test_warning_code_must_be_structured() -> None:
    with pytest.raises(ValidationError, match="String should match pattern"):
        ParseWarning(
            code="image download failed",
            message="图片下载失败",
        )
