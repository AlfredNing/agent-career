import pytest
from pydantic import ValidationError

from rag_ingest.models import Block


def test_text_block_accepts_content() -> None:
    block = Block(
        block_id="b-001",
        order=0,
        type="text",
        source_kind="native",
        content="检查液压油位。",
        page=3,
    )

    assert block.content == "检查液压油位。"
    assert block.structure.role == "body"
    assert block.structure.heading_path == []


def test_text_block_rejects_blank_content() -> None:
    with pytest.raises(ValidationError, match="必须包含非空字符串 content"):
        Block(
            block_id="b-002",
            order=0,
            type="text",
            source_kind="native",
            content="   ",
        )


def test_image_block_requires_asset_path() -> None:
    with pytest.raises(ValidationError, match="必须设置 asset_path"):
        Block(
            block_id="b-003",
            order=0,
            type="image",
            source_kind="caption",
        )


def test_table_block_rejects_ragged_rows() -> None:
    with pytest.raises(ValidationError, match="列数必须相同"):
        Block(
            block_id="b-004",
            order=0,
            type="table",
            source_kind="native",
            content=[
                ["检查项目", "标准值"],
                ["液压油位"],
            ],
        )


@pytest.mark.parametrize(
    "bad_timestamp",
    [
        [1.0],
        [3.0, 2.0],
        [-1.0, 2.0],
    ],
)
def test_transcript_rejects_invalid_timestamp(
        bad_timestamp: list[float],
) -> None:
    with pytest.raises(ValidationError):
        Block(
            block_id="b-005",
            order=0,
            type="transcript",
            source_kind="asr",
            content="视频转写内容",
            timestamp=bad_timestamp,
        )


def test_transcript_accepts_valid_timestamp() -> None:
    block = Block(
        block_id="b-006",
        order=0,
        type="transcript",
        source_kind="asr",
        content="视频转写内容",
        timestamp=[12.5, 18.0],
    )

    assert block.timestamp == [12.5, 18.0]
