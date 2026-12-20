import pytest
from pydantic import ValidationError

from rag_ingest.models import StructureContext


def test_heading_path_is_normalized() -> None:
    context = StructureContext(
        role="heading",
        heading_path=[" 第三章 液压系统 ", "3.2 日常检查"],
    )

    assert context.heading_path == [
        "第三章 液压系统",
        "3.2 日常检查",
    ]


def test_heading_requires_heading_path() -> None:
    with pytest.raises(ValidationError, match="必须提供 heading_path"):
        StructureContext(role="heading")


def test_heading_path_rejects_blank_segment() -> None:
    with pytest.raises(ValidationError, match="不能包含空标题"):
        StructureContext(
            role="heading",
            heading_path=["第三章 液压系统", " "],
        )
