from pathlib import Path

from rag_ingest.loaders.markdown import MarkdownLoader


def test_markdown_loader_builds_blocks_and_structure(
        tmp_path: Path,
) -> None:
    source = tmp_path / "demo.md"
    source.write_text(
        """
# 主标题

正文内容。

> 来源：央视财经

![设备示意图](https://example.com/images/device.png?version=1)

## 3.2 日常检查

检查液压油位。
""".strip(),
        encoding="utf-8",
    )

    document = MarkdownLoader().load(
        source,
        doc_id="md-demo",
        source_path="raw/demo.md",
    )

    assert document.title == "主标题"
    assert [block.type for block in document.blocks] == [
        "text",
        "text",
        "text",
        "image",
        "text",
        "text",
    ]

    assert document.blocks[0].structure.role == "heading"
    assert document.blocks[0].structure.heading_path == ["主标题"]

    assert document.blocks[1].structure.role == "body"
    assert document.blocks[1].structure.heading_path == ["主标题"]

    assert document.blocks[2].content == "来源：央视财经"

    image_block = document.blocks[3]
    assert image_block.caption == "设备示意图"
    assert image_block.asset_path == "assets/md-demo/img_0000.png"

    assert document.blocks[4].structure.role == "heading"
    assert document.blocks[4].structure.heading_path == [
        "主标题",
        "3.2 日常检查",
    ]

    assert document.blocks[5].structure.heading_path == [
        "主标题",
        "3.2 日常检查",
    ]

    assert len(document.assets) == 1
    assert document.assets[0].source_uri == (
        "https://example.com/images/device.png?version=1"
    )


def test_markdown_loader_parses_table(
        tmp_path: Path,
) -> None:
    source = tmp_path / "table.md"
    source.write_text(
        """
# 参数表

| 项目 | 标准值 |
|---|---|
| 液压油位 | 刻度线以上 |
| 压力 | 32 MPa |
""".strip(),
        encoding="utf-8",
    )

    document = MarkdownLoader().load(
        source,
        doc_id="md-table",
    )

    table = document.blocks[1]

    assert table.type == "table"
    assert table.content == [
        ["项目", "标准值"],
        ["液压油位", "刻度线以上"],
        ["压力", "32 MPa"],
    ]
    assert table.structure.heading_path == ["参数表"]


def test_markdown_loader_parses_lists(
        tmp_path: Path,
) -> None:
    source = tmp_path / "lists.md"
    source.write_text(
        """
# 检查步骤

- 检查油位
- 检查管路

1. 启动发动机
2. 观察压力
""".strip(),
        encoding="utf-8",
    )

    document = MarkdownLoader().load(
        source,
        doc_id="md-lists",
    )

    contents = [
        block.content
        for block in document.blocks
        if block.type == "text" and block.structure.role == "body"
    ]

    assert contents == [
        "- 检查油位",
        "- 检查管路",
        "1. 启动发动机",
        "2. 观察压力",
    ]
