from __future__ import annotations
from pathlib import PurePosixPath

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator, JsonValue


class ContractModel(BaseModel):
    """所有数据契约类型的公共基类"""
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True
    )


# 块的类型
BlockType = Literal["text", "table", "image", "transcript"]

# 来源分类
SourceKind = Literal["native", "ocr", "asr", "caption"]

# 结构层级
StructureRole = Literal["heading", "body"]


class StructureContext(ContractModel):
    """描述 block 在文档结构中的位置"""

    role: StructureRole = "body"
    heading_path: list[str] = Field(default_factory=list)

    @field_validator("heading_path")
    @classmethod
    def validate_heading_path(cls, value: list[str]):
        cleaned: list[str] = []

        for part in value:
            normalized = part.strip()
            if not normalized:
                raise ValueError("heading_path 不能包含空标题")
            cleaned.append(normalized)

        return cleaned

    @model_validator(mode="after")
    def require_path_for_heading(self) -> StructureContext:
        if self.role == "heading" and not self.heading_path:
            raise ValueError("heading 类型的 Block 必须提供 heading_path")

        return self


AssetType = Literal["image", "audio", "video"]


def normalize_asset_path(value: str) -> str:
    """校验并规范化 asserts的路径"""
    raw = value.strip()
    path = PurePosixPath(raw)
    if not raw or "\\" in raw:
        raise ValueError("asset_path 必须使用 POSIX 格式的相对路径")
    if path.is_absolute():
        raise ValueError("asset_path 不能是绝对路径")

    if ".." in path.parts:
        raise ValueError("asset_path 不能包含 ..")

    if len(path.parts) < 2 or path.parts[0] != "assets":
        raise ValueError("asset_path 必须位于 assets/ 目录下")

    return path.as_posix()


class Asset(ContractModel):
    """一个被抽取出来的二进制附件"""
    asset_id: str = Field(min_length=1)
    type: AssetType
    path: str
    source_uri: str | None = None
    page: int | None = Field(default=None, ge=1)

    @field_validator("asset_id")
    @classmethod
    def valid_assert_id(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("asset_id 不能为空")
        return normalized

    @field_validator("path")
    @classmethod
    def valid_path(cls, path):
        return normalize_asset_path(path)

    @field_validator("source_uri")
    @classmethod
    def validate_source_uri(cls, value: str | None) -> str | None:
        if value is None:
            return None

        normalized = value.strip()
        if not normalized:
            raise ValueError("source_uri 不能是空字符串，请使用 None 表示未知")

        return normalized


class Block(ContractModel):
    """可被检索和引用的内容单元"""

    block_id: str = Field(min_length=1)
    order: int = Field(ge=0)
    type: BlockType
    source_kind: SourceKind

    content: str | list[list[str]] | None = Field(default=None)
    page: int | None = Field(default=None, ge=1)
    timestamp: list[float] | None = None
    asset_path: str | None = None
    caption: str | None = None
    structure: StructureContext = Field(default_factory=StructureContext)

    @field_validator("block_id")
    @classmethod
    def valid_block_id(cls, value: str):
        normalized = value.strip()
        if not normalized:
            raise ValueError("block_id 不能为空")
        return normalized

    @field_validator("asset_path")
    @classmethod
    def validate_asset_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_asset_path(value)

    @field_validator("caption")
    @classmethod
    def validate_caption(cls, value: str | None) -> str | None:
        if value is None:
            return None

        normalized = value.strip()
        if not normalized:
            raise ValueError("caption 不能是空字符串，请使用 None 表示尚未生成")

        return normalized

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None

        if len(value) != 2:
            raise ValueError("timestamp 必须是 [开始秒数, 结束秒数]")

        start, end = value

        if start < 0:
            raise ValueError("timestamp 开始时间不能小于 0")

        if end < start:
            raise ValueError("timestamp 结束时间不能早于开始时间")

        return value

    @model_validator(mode="after")
    def validate_payload_for_type(self) -> Block:
        if self.type in {"text", "transcript"}:
            if not isinstance(self.content, str) or not self.content.strip():
                raise ValueError(f"{self.type} Block 必须包含非空字符串 content")

            if self.asset_path is not None:
                raise ValueError(f"{self.type} Block 不能设置 asset_path")

        elif self.type == "table":
            if not isinstance(self.content, list) or not self.content:
                raise ValueError("table Block 的 content 必须是非空的二维数组")

            if any(not row for row in self.content):
                raise ValueError("table Block 不能包含空行")

            width = len(self.content[0])
            if any(len(row) != width for row in self.content):
                raise ValueError("table Block 每一行的列数必须相同")

            if self.asset_path is not None:
                raise ValueError("table Block 不能设置 asset_path")

        elif self.type == "image":
            if self.content is not None:
                raise ValueError("image Block 的 content 必须为 None，因为图片本体在 Asset 中")

            if self.asset_path is None:
                raise ValueError("image Block 必须设置 asset_path")

        if self.type in {"text", "table"} and self.timestamp is not None:
            raise ValueError(f"{self.type} Block 不能设置视频 timestamp")

        if self.type == "transcript" and self.timestamp is None:
            raise ValueError("transcript Block 必须设置 timestamp")

        return self


DocType = Literal["markdown", "pdf", "video"]


class ParseWarning(ContractModel):
    """一条结构化、可统计的解析告ParseWarning警。"""

    code: str = Field(min_length=1,
                      pattern=r"^[A-Z][A-Z0-9_]*$",
                      )
    message: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    asset_id: str | None = None

    @field_validator("message")
    @classmethod
    def valid_message(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("warning message 不能为空")
        return normalized


class ParseMeta(ContractModel):
    """解析过程元数据"""
    warnings: list[ParseWarning] = Field(default_factory=list)


class ParsedDoc(ContractModel):
    """一篇文档的完整解析结果。"""

    doc_id: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    doc_type: DocType
    title: str = Field(min_length=1)

    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    blocks: list[Block] = Field(default_factory=list)
    assets: list[Asset] = Field(default_factory=list)
    parse_meta: ParseMeta = Field(default_factory=ParseMeta)

    @field_validator("doc_id", "source_path", "title")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("文档标识、来源路径和标题不能为空")
        return normalized

    @model_validator(mode="after")
    def validate_document_integrity(self) -> ParsedDoc:
        block_ids = [block.block_id for block in self.blocks]
        if len(block_ids) != len(set(block_ids)):
            raise ValueError("同一篇文档中的 block_id 不能重复")

        orders = [block.order for block in self.blocks]
        if orders != list(range(len(self.blocks))):
            raise ValueError("blocks 必须按 order 从 0 开始连续排列")

        asset_ids = [asset.asset_id for asset in self.assets]
        if len(asset_ids) != len(set(asset_ids)):
            raise ValueError("同一篇文档中的 asset_id 不能重复")

        asset_paths = [asset.path for asset in self.assets]
        if len(asset_paths) != len(set(asset_paths)):
            raise ValueError("同一篇文档中的 asset path 不能重复")

        assets_by_path = {asset.path: asset for asset in self.assets}
        used_image_paths: set[str] = set()

        for block in self.blocks:
            if block.asset_path is None:
                continue

            asset = assets_by_path.get(block.asset_path)
            if asset is None:
                raise ValueError(
                    f"Block {block.block_id} 引用了不存在的 asset_path: "
                    f"{block.asset_path}"
                )

            if asset.type != "image":
                raise ValueError(
                    f"image Block 只能引用 image Asset，"
                    f"当前引用类型为 {asset.type}"
                )

            if (
                    block.page is not None
                    and asset.page is not None
                    and block.page != asset.page
            ):
                raise ValueError(
                    f"Block {block.block_id} 与 Asset {asset.asset_id} 的页码不一致"
                )

            used_image_paths.add(asset.path)

        for asset in self.assets:
            if asset.type == "image" and asset.path not in used_image_paths:
                raise ValueError(
                    f"image Asset {asset.asset_id} 没有被任何 image Block 引用"
                )

        return self
