from __future__ import annotations
from dataclasses import dataclass
from pathlib import PurePosixPath, Path
from typing import Any, Literal, Iterator
import re
from urllib.parse import urlsplit

import mistune

from rag_ingest.naming import safe_segment
from rag_ingest.models import Block, Asset, ParseWarning, StructureContext, ParsedDoc, ParseMeta

MarkdownNode = dict[str, Any]


@dataclass(frozen=True)
class _InlinePart:
    kind: Literal["text", "image"]
    value: str
    url: str | None = None


def _inline_text(
        nodes: list[MarkdownNode] | None
) -> str:
    parts: list[str] = []

    for node in nodes or []:
        kind = node.get("type")

        if kind in {"text", "codespan", "inline_html"}:
            parts.append(node.get("raw", ""))
        elif kind in {"softbreak", "linebreak"}:
            parts.append("\n")
        elif "children" in node:
            parts.append(_inline_text(node["children"]))

    return "".join(parts).strip()


def _walk_inline(nodes: list[MarkdownNode] | None) -> Iterator[_InlinePart]:
    for node in nodes or []:
        kind = node.get("type")

        if kind == "image":
            yield _InlinePart(
                kind="image",
                value=_inline_text(node.get("children")),
                url=(node.get("attrs") or {}).get("url")
            )
        elif kind in {"text", "codespan", "inline_html"}:
            yield _InlinePart(kind="text", value=node.get("raw", ""))
        elif kind in {"softbreak", "linebreak"}:
            yield _InlinePart(kind="text", value="\n")
        elif "children" in node:
            yield from _walk_inline(node["children"])


def _image_suffix(source: str) -> str:
    path = urlsplit(source).path if "://" in source else source
    path = path.split("#", 1)[0].split("?", 1)[0]

    suffix = PurePosixPath(path).suffix.lower()
    if re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        return suffix
    return ".img"


class _MarkdownBuilder:
    def __init__(self, doc_id: str) -> None:
        self.doc_id = doc_id
        self.blocks: list[Block] = []
        self.assets: list[Asset] = []
        self.warnings: list[ParseWarning] = []

        self.title: str | None = None
        self.heading_stack: list[str] = []
        self.asset_index = 0

    def consume(self, nodes: list[MarkdownNode]) -> None:
        for node in nodes:
            self._convert_node(node)

    def _convert_node(self, node: MarkdownNode) -> None:
        kind = node.get("type")

        if kind in {"blank_line", "thematic_break"}:
            return

        if kind == "heading":
            level = int((node.get("attrs") or {}).get("level", 1))
            text = _inline_text(node.get("children"))
            self._add_heading(level=level, content=text)
            return

        if kind == "paragraph":
            self._consume_inline(node.get("children", []))
            return

        if kind == "block_quote":
            self.consume(node.get("children", []))
            return

        if kind == "block_code":
            self._add_code_block(node)
            return

        if kind == "table":
            self._add_table(node)
            return

        if kind == "list":
            self._add_list(node)
            return

        self._add_warning(
            code="UNSUPPORTED_MARKDOWN_NODE",
            message=f"暂不支持的 Markdown 节点: {kind}",
        )

    def _add_heading(self, *, level: int, content: str) -> None:
        normalized = content.strip()
        if not normalized:
            self._add_warning(
                code="EMPTY_HEADING",
                message="忽略了一个空标题",
            )
            return

        level = max(level, 1)
        self.heading_stack = self.heading_stack[: level - 1]
        self.heading_stack.append(normalized)

        if level == 1 and self.title is None:
            self.title = normalized

        self._append_block(
            type="text",
            source_kind="native",
            content=normalized,
            role="heading",
        )

    def _consume_inline(self,
                        nodes: list[MarkdownNode],
                        *,
                        prefix: str = ""
                        ) -> None:
        buffer: list[str] = []
        prefix_pending = prefix

        def flush_text() -> None:
            nonlocal prefix_pending

            content = "".join(buffer).strip()
            buffer.clear()

            if not content:
                return

            if prefix_pending:
                content = f"{prefix_pending}{content}"
                prefix_pending = ""

            self._append_block(
                type="text",
                source_kind="native",
                content=content,
                role="body",
            )

        for part in _walk_inline(nodes):
            if part.kind == "text":
                buffer.append(part.value)
            else:
                flush_text()
                prefix_pending = ""
                self._add_image(
                    source_uri=part.url or "",
                    alt_text=part.value,
                )

        flush_text()

    def _add_image(self, *, source_uri: str, alt_text: str) -> None:
        normalized_source = source_uri.strip()
        if not normalized_source:
            self._add_warning(
                code="IMAGE_SOURCE_MISSING",
                message="Markdown 图片缺少 url，已跳过",
            )
            return

        index = self.asset_index
        self.asset_index += 1

        asset_id = f"{self.doc_id}#a-{index:04d}"
        asset_path = (
            f"assets/{safe_segment(self.doc_id)}/"
            f"img_{index:04d}{_image_suffix(normalized_source)}"
        )

        self.assets.append(
            Asset(
                asset_id=asset_id,
                type="image",
                path=asset_path,
                source_uri=normalized_source,
            )
        )

        caption = alt_text.strip() or None

        self._append_block(
            type="image",
            source_kind="native" if caption else "caption",
            asset_path=asset_path,
            caption=caption,
            role="body",
        )

    def _add_code_block(self, node: MarkdownNode) -> None:
        code = str(node.get("raw", "")).rstrip("\n")
        if not code.strip():
            return

        info = str((node.get("attrs") or {}).get("info") or "").strip()
        content = f"```{info}\n{code}\n```"

        self._append_block(
            type="text",
            source_kind="native",
            content=content,
            role="body",
        )

    def _append_block(
            self,
            *,
            type: str,
            source_kind: str,
            role: Literal["heading", "body"],
            content: str | list[list[str]] | None = None,
            asset_path: str | None = None,
            caption: str | None = None,
    ) -> None:
        block = Block(
            block_id=f"{self.doc_id}#b-{len(self.blocks):04d}",
            order=len(self.blocks),
            type=type,
            source_kind=source_kind,
            content=content,
            asset_path=asset_path,
            caption=caption,
            structure=StructureContext(
                role=role,
                heading_path=list(self.heading_stack),
            ),
        )

        self.blocks.append(block)

    def _add_warning(self, *, code: str, message: str) -> None:
        self.warnings.append(
            ParseWarning(
                code=code,
                message=message,
            )
        )

    def _add_table(self, node: MarkdownNode):
        rows: list[list[str]] = []

        for section in node.get("children", []):
            section_type = section.get("type")

            if section_type == "table_head":
                cells = [
                    _inline_text(cell.get("children"))
                    for cell in section.get("children", [])
                ]

                if cells:
                    rows.append(cells)
            elif section_type == "table_body":
                for row in section.get("children", []):
                    if row.get("type") != "table_row":
                        continue

                    cells = [
                        _inline_text(cell.get("children"))
                        for cell in row.get("children", [])
                    ]
                    if cells:
                        rows.append(cells)
        if not rows:
            self._add_warning(
                code="EMPTY_TABLE",
                message="忽略了一个空表格",
            )
            return
        width = max(len(row) for row in rows)
        normalized = [
            row + [""] * (width - len(row))
            for row in rows
        ]
        self._append_block(
            type="table",
            source_kind="native",
            content=normalized,
            role="body",
        )

    def _add_list(
            self,
            node: MarkdownNode,
            *,
            depth: int = 0,
    ) -> None:
        attrs = node.get("attrs") or {}
        ordered = bool(attrs.get("ordered", False))
        start = int(attrs.get("start", 1) or 1)
        indent = "  " * depth

        for index, item in enumerate(node.get("children", [])):
            if item.get("type") != "list_item":
                continue

            marker = f"{start + index}. " if ordered else "- "
            item_prefix = f"{indent}{marker}"
            first_content = True

            for child in item.get("children", []):
                child_type = child.get("type")

                if child_type in {"paragraph", "block_text"}:
                    prefix = (
                        item_prefix
                        if first_content
                        else " " * len(item_prefix)
                    )
                    self._consume_inline(
                        child.get("children", []),
                        prefix=prefix,
                    )
                    first_content = False

                elif child_type == "list":
                    self._add_list(child, depth=depth + 1)

                else:
                    self._convert_node(child)


class MarkdownLoader:
    """将 markdown 文件统一解析为 ParsedDoc"""

    def __init__(self) -> None:
        self._markdown = mistune.create_markdown(
            renderer="ast",
            plugins=["table"]
        )

    def load(self,
             path: Path,
             *,
             doc_id: str,
             source_path: str | None = None,
             ) -> ParsedDoc:
        text = path.read_text(encoding="utf-8")
        ast = self._markdown(text)

        builder = _MarkdownBuilder(doc_id=doc_id)
        builder.consume(ast)

        return ParsedDoc(
            doc_id=doc_id,
            source_path=source_path or path.name,
            doc_type="markdown",
            title=builder.title or path.stem or "Untitled",
            blocks=builder.blocks,
            assets=builder.assets,
            parse_meta=ParseMeta(warnings=builder.warnings),
        )
