from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_ingest.models import Block, ParsedDoc
from rag_ingest.writer import OutputWriter


def make_document(doc_id: str = "doc-001") -> ParsedDoc:
    return ParsedDoc(
        doc_id=doc_id,
        source_path="raw/demo.md",
        doc_type="markdown",
        title="中文标题",
        blocks=[
            Block(
                block_id=f"{doc_id}#b-0000",
                order=0,
                type="text",
                source_kind="native",
                content="正文内容",
            )
        ],
    )


def test_writer_outputs_utf8_json_array(
        tmp_path: Path,
) -> None:
    writer = OutputWriter(tmp_path)
    target = writer.write_documents([make_document()])

    assert target == tmp_path.resolve() / "parsed_docs.json"

    raw_text = target.read_text(encoding="utf-8")
    assert "中文标题" in raw_text

    data = json.loads(raw_text)
    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["doc_id"] == "doc-001"
    assert data[0]["blocks"][0]["content"] == "正文内容"

    restored = ParsedDoc.model_validate(data[0])
    assert restored.doc_id == "doc-001"


def test_writer_omits_none_fields(
        tmp_path: Path,
) -> None:
    writer = OutputWriter(tmp_path)
    target = writer.write_documents([make_document()])

    data = json.loads(target.read_text(encoding="utf-8"))
    block = data[0]["blocks"][0]

    assert "page" not in block
    assert "timestamp" not in block
    assert "asset_path" not in block


def test_writer_rejects_duplicate_doc_ids(
        tmp_path: Path,
) -> None:
    writer = OutputWriter(tmp_path)

    with pytest.raises(ValueError, match="doc_id 不能重复"):
        writer.write_documents(
            [
                make_document("same-id"),
                make_document("same-id"),
            ]
        )

    assert not (tmp_path / "parsed_docs.json").exists()
